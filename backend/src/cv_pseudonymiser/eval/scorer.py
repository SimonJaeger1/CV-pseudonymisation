"""Evaluation scorer for the 30-CV synthetic dataset.

Computes precision/recall/F1 — overall, per identifier category (NAME, DOB,
ADDRESS, EMAIL, PHONE), and per quality group (A/B/C) — for any callable
that maps extracted CV text to a list of :class:`IdentifierEntity`
predictions.

The scoring math, the run loop, and the CLI / report writers are kept
separate so the math can be unit-tested without the LLM.

Matching rule — exact match at entity level:

* Ground-truth and predicted texts are normalised with the same
  ``_normalise_whitespace`` rule that ``dataset.py`` uses for round-trip
  extraction, which shields the scorer from layout-induced whitespace
  drift inside pdfplumber's ``layout=True`` output.
* Predicted texts are deduplicated per category before scoring — if the
  LLM says NAME="Anna Müller" twice, that's one detection.
* Set semantics: GT is 0 or 1 expected value per category per case.
  - GT present, expected ∈ predictions → TP=1; extras are FPs.
  - GT present, expected ∉ predictions → FN=1; every prediction is an FP.
  - GT null, no predictions → not counted (true negative).
  - GT null, predictions present → every prediction is an FP.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from ..models.entity import EntityType, IdentifierEntity
from .ground_truth import (
    GROUP_DESCRIPTIONS,
    IDENTIFIER_FIELDS,
    Identifiers,
    load_ground_truth,
)

# The five direct identifier categories the prototype detects, in the
# canonical order surfaced in tables and reports.
CATEGORIES: tuple[EntityType, ...] = (
    EntityType.NAME,
    EntityType.DOB,
    EntityType.ADDRESS,
    EntityType.EMAIL,
    EntityType.PHONE,
)

#: Map ground-truth manifest field names to ``EntityType`` enum values.
_FIELD_TO_TYPE: dict[str, EntityType] = {
    "name": EntityType.NAME,
    "dob": EntityType.DOB,
    "address": EntityType.ADDRESS,
    "email": EntityType.EMAIL,
    "phone": EntityType.PHONE,
}

#: Inverse lookup: category enum → manifest field name.
_TYPE_TO_FIELD: dict[EntityType, str] = {v: k for k, v in _FIELD_TO_TYPE.items()}

# Resolve the dataset directory the same way `dataset.py` does:
# parents[4] = app/, then data/eval/.
DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "eval"
PDF_DIR = DATA_DIR / "pdfs"
MANIFEST_PATH = DATA_DIR / "ground_truth.json"
DEFAULT_RUNS_DIR = DATA_DIR / "runs"


Detector = Callable[[str], list[IdentifierEntity]]

# Matches the ``# Version: <X>`` line in the prompt header. Anchored to a
# line start so a stray "Version:" inside the prose body cannot match.
_PROMPT_VERSION_RE = re.compile(r"^# Version:\s*(\S+)", re.MULTILINE)


def read_prompt_version() -> str | None:
    """Extract the active prompt's version string (e.g. ``"2"``).

    Same reason the ground-truth manifest carries ``schema_version``:
    a chapter 3.4 number quoting "F1 = 0.92 with gemma4:e4b" stays
    unambiguous only if the prompt that produced it can be identified.
    Returns ``None`` if the header line is missing — in which case the run
    metadata records ``null`` rather than crashing the run.
    """

    # Lazy import: keeps the unit tests' import graph small (the prompt
    # loader itself is in services.llm_detect, which other tests already
    # cover).
    from ..services.llm_detect import load_prompt  # noqa: PLC0415

    match = _PROMPT_VERSION_RE.search(load_prompt())
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Pure scoring math
# ---------------------------------------------------------------------------


def _normalise_whitespace(s: str) -> str:
    """Same rule as `dataset._normalise_whitespace` — collapse runs of
    whitespace to a single space.

    Duplicated rather than imported so the scorer keeps loading even when the
    optional reportlab dev extras (which `dataset.py` indirectly imports) are
    not installed.
    """

    return " ".join(s.split())


@dataclass(frozen=True)
class CategoryCount:
    """TP/FP/FN counts for one (category, scope) tuple."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "CategoryCount") -> "CategoryCount":
        return CategoryCount(
            tp=self.tp + other.tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
        )

    @property
    def support(self) -> int:
        """Number of expected positives — the conventional ``support`` column."""

        return self.tp + self.fn


@dataclass(frozen=True)
class Metrics:
    """Precision / recall / F1 derived from one TP/FP/FN bundle.

    The conventions match scikit-learn's `precision_recall_fscore_support`:
    when the denominator is zero, the metric is reported as 0.0 rather than
    raising — chapter 3.4 will narrate any such degenerate cases explicitly.
    """

    precision: float
    recall: float
    f1: float
    support: int  # expected positives (TP + FN)
    tp: int
    fp: int
    fn: int

    @classmethod
    def from_counts(cls, c: CategoryCount) -> "Metrics":
        precision = c.tp / (c.tp + c.fp) if (c.tp + c.fp) > 0 else 0.0
        recall = c.tp / (c.tp + c.fn) if (c.tp + c.fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return cls(
            precision=precision,
            recall=recall,
            f1=f1,
            support=c.support,
            tp=c.tp,
            fp=c.fp,
            fn=c.fn,
        )


@dataclass
class CasePrediction:
    """Per-case scoring artefact — keeps the raw evidence so the error
    analysis can reason about which entities went where."""

    case_id: str
    quality_group: str
    notes: str
    extracted_chars: int
    predicted: dict[str, list[str]]  # category → list of normalised pred texts (sorted, deduped)
    expected: dict[str, str | None]  # category → normalised GT (or None)
    counts: dict[str, CategoryCount]  # category → TP/FP/FN
    error: str | None = None  # populated if extract/detect raised


def score_case(
    *,
    expected: Identifiers,
    predictions: Iterable[IdentifierEntity],
) -> tuple[dict[str, list[str]], dict[str, str | None], dict[str, CategoryCount]]:
    """Score one case. Returns (predicted_by_cat, expected_by_cat, counts_by_cat).

    All texts are whitespace-normalised before comparison. Predicted texts
    are deduplicated per category before scoring — duplicate detections of
    the same value count once.
    """

    # Bucket predictions by category, normalising and deduplicating.
    pred_by_cat: dict[EntityType, set[str]] = {cat: set() for cat in CATEGORIES}
    for ent in predictions:
        if ent.type in pred_by_cat:
            pred_by_cat[ent.type].add(_normalise_whitespace(ent.text))

    # Normalised expected values (None for absent fields).
    exp_by_cat: dict[EntityType, str | None] = {}
    for field_name in IDENTIFIER_FIELDS:
        cat = _FIELD_TO_TYPE[field_name]
        v = getattr(expected, field_name)
        exp_by_cat[cat] = _normalise_whitespace(v) if v is not None else None

    counts: dict[str, CategoryCount] = {}
    predicted_out: dict[str, list[str]] = {}
    expected_out: dict[str, str | None] = {}

    for cat in CATEGORIES:
        preds = pred_by_cat[cat]
        gt = exp_by_cat[cat]
        if gt is not None:
            if gt in preds:
                tp = 1
                fp = len(preds) - 1
                fn = 0
            else:
                tp = 0
                fp = len(preds)
                fn = 1
        else:
            tp = 0
            fp = len(preds)
            fn = 0
        counts[cat.value] = CategoryCount(tp=tp, fp=fp, fn=fn)
        predicted_out[cat.value] = sorted(preds)
        expected_out[cat.value] = gt

    return predicted_out, expected_out, counts


def aggregate(cases: list[CasePrediction]) -> dict:
    """Roll per-case counts up to per-category, per-group, and overall metrics.

    Returns a JSON-serialisable dict suitable for writing as the report body.
    """

    by_cat: dict[str, CategoryCount] = {cat.value: CategoryCount() for cat in CATEGORIES}
    by_group: dict[str, dict[str, CategoryCount]] = {
        g: {cat.value: CategoryCount() for cat in CATEGORIES} for g in ("A", "B", "C")
    }
    overall = CategoryCount()

    for case in cases:
        if case.error is not None:
            # Extraction/detection blew up for this case — nothing was
            # predicted, so every present GT identifier becomes an FN. That
            # mirrors what would have happened in production (the upload
            # endpoint would have skipped the file), but the case is also
            # surfaced separately under ``errors`` in the JSON report.
            for cat_name, gt in case.expected.items():
                if gt is not None:
                    fn_count = CategoryCount(fn=1)
                    by_cat[cat_name] = by_cat[cat_name] + fn_count
                    by_group[case.quality_group][cat_name] = (
                        by_group[case.quality_group][cat_name] + fn_count
                    )
                    overall = overall + fn_count
            continue
        for cat_name, c in case.counts.items():
            by_cat[cat_name] = by_cat[cat_name] + c
            by_group[case.quality_group][cat_name] = (
                by_group[case.quality_group][cat_name] + c
            )
            overall = overall + c

    return {
        "overall": _metrics_dict(Metrics.from_counts(overall)),
        "per_category": {
            cat.value: _metrics_dict(Metrics.from_counts(by_cat[cat.value]))
            for cat in CATEGORIES
        },
        "per_group": {
            g: {
                "overall": _metrics_dict(
                    Metrics.from_counts(_sum_counts(by_group[g].values()))
                ),
                "per_category": {
                    cat.value: _metrics_dict(Metrics.from_counts(by_group[g][cat.value]))
                    for cat in CATEGORIES
                },
            }
            for g in ("A", "B", "C")
        },
    }


def _sum_counts(counts: Iterable[CategoryCount]) -> CategoryCount:
    total = CategoryCount()
    for c in counts:
        total = total + c
    return total


def _metrics_dict(m: Metrics) -> dict:
    return {
        "precision": round(m.precision, 4),
        "recall": round(m.recall, 4),
        "f1": round(m.f1, 4),
        "support": m.support,
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
    }


# ---------------------------------------------------------------------------
# Run loop
# ---------------------------------------------------------------------------


def _build_identifiers_from_manifest(case_entry: dict) -> Identifiers:
    ids = case_entry["identifiers"]
    return Identifiers(
        name=ids.get("name"),
        dob=ids.get("dob"),
        address=ids.get("address"),
        email=ids.get("email"),
        phone=ids.get("phone"),
    )


def run_evaluation(
    *,
    detect: Detector,
    pdf_dir: Path = PDF_DIR,
    manifest_path: Path = MANIFEST_PATH,
    extract_text_fn: Callable[[Path], str] | None = None,
    case_filter: set[str] | None = None,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> tuple[list[CasePrediction], dict, dict]:
    """Run the full extract → detect → score loop over the 30-CV dataset.

    ``extract_text_fn`` defaults to a thin wrapper around the prototype's
    ``services.pdf_extract.extract_text``. It is parameterised so unit tests
    can short-circuit PDF reading and just feed text into the detector.

    ``case_filter`` is an optional ``{"A01", "B05", ...}`` set to restrict
    the run to a subset (useful for debugging individual cases).

    ``on_progress(case_id, index, total, status)`` is called once per case so
    a CLI caller can render a progress line. ``status`` is one of
    ``"running"``, ``"done"``, ``"error"``.

    Returns ``(case_predictions, aggregate_metrics, manifest)``.
    """

    if extract_text_fn is None:
        extract_text_fn = _default_extract_text

    manifest = load_ground_truth(manifest_path)
    cases = manifest["cases"]
    if case_filter is not None:
        cases = [c for c in cases if c["id"] in case_filter]
        if not cases:
            raise SystemExit(f"no cases matched filter {sorted(case_filter)!r}")

    case_predictions: list[CasePrediction] = []
    total = len(cases)
    for index, case_entry in enumerate(cases, start=1):
        case_id = case_entry["id"]
        group = case_entry["quality_group"]
        notes = case_entry.get("notes", "")
        expected = _build_identifiers_from_manifest(case_entry)

        if on_progress is not None:
            on_progress(case_id, index, total, "running")

        try:
            text = extract_text_fn(pdf_dir / case_entry["filename"])
            predictions = detect(text)
        except Exception as exc:
            case_predictions.append(
                CasePrediction(
                    case_id=case_id,
                    quality_group=group,
                    notes=notes,
                    extracted_chars=0,
                    predicted={cat.value: [] for cat in CATEGORIES},
                    expected={
                        cat.value: (
                            _normalise_whitespace(getattr(expected, _TYPE_TO_FIELD[cat]))
                            if getattr(expected, _TYPE_TO_FIELD[cat]) is not None
                            else None
                        )
                        for cat in CATEGORIES
                    },
                    counts={cat.value: CategoryCount() for cat in CATEGORIES},
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            if on_progress is not None:
                on_progress(case_id, index, total, "error")
            continue

        predicted_out, expected_out, counts = score_case(
            expected=expected, predictions=predictions
        )
        case_predictions.append(
            CasePrediction(
                case_id=case_id,
                quality_group=group,
                notes=notes,
                extracted_chars=len(text),
                predicted=predicted_out,
                expected=expected_out,
                counts=counts,
            )
        )
        if on_progress is not None:
            on_progress(case_id, index, total, "done")

    metrics = aggregate(case_predictions)
    return case_predictions, metrics, manifest


def _default_extract_text(pdf_path: Path) -> str:
    """Thin wrapper around the prototype's PDF extractor.

    Imported lazily so unit tests that mock ``extract_text_fn`` don't need
    pdfplumber at import time.
    """

    from ..services.pdf_extract import extract_text  # noqa: PLC0415 (lazy import is intentional)

    with pdf_path.open("rb") as f:
        return extract_text(f)


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------


def build_report(
    *,
    case_predictions: list[CasePrediction],
    metrics: dict,
    manifest: dict,
    run_meta: dict,
) -> dict:
    """Assemble the full JSON report body."""

    return {
        "run": run_meta,
        "dataset": {
            "schema_version": manifest.get("schema_version"),
            "generated_at": manifest.get("generated_at"),
            "groups": manifest.get("groups"),
            "case_count": len(manifest.get("cases", [])),
            "scored_case_count": len(case_predictions),
        },
        "metrics": metrics,
        "cases": [_case_to_dict(c) for c in case_predictions],
    }


def _case_to_dict(c: CasePrediction) -> dict:
    return {
        "case_id": c.case_id,
        "quality_group": c.quality_group,
        "notes": c.notes,
        "extracted_chars": c.extracted_chars,
        "expected": c.expected,
        "predicted": c.predicted,
        "counts": {
            cat: {"tp": v.tp, "fp": v.fp, "fn": v.fn} for cat, v in c.counts.items()
        },
        "error": c.error,
    }


def write_json_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_markdown_report(report: dict, path: Path) -> None:
    """Write a thesis-ready markdown summary (chapter 3.4 input).

    Three tables: overall + per-category, per-group overall, per-group ×
    per-category. Per-case lines are not included — those live in the JSON
    report so the markdown stays a readable digest.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    run = report.get("run", {})
    dataset = report.get("dataset", {})

    lines.append("# CV pseudonymiser — evaluation results")
    lines.append("")
    lines.append(f"- **Model:** `{run.get('model', '')}`")
    lines.append(f"- **Endpoint:** `{run.get('base_url', '')}`")
    prompt_version = run.get("prompt_version")
    if prompt_version is not None:
        lines.append(f"- **Prompt version:** v{prompt_version}")
    lines.append(f"- **Run started:** {run.get('started_at', '')}")
    lines.append(f"- **Wall-clock:** {run.get('duration_seconds', 0):.1f} s")
    lines.append(f"- **Dataset:** {dataset.get('case_count', 0)} cases "
                 f"(generated {dataset.get('generated_at', '')})")
    lines.append("")

    metrics = report["metrics"]

    lines.append("## Overall and per category")
    lines.append("")
    lines.append("| Category | Precision | Recall | F1 | Support | TP | FP | FN |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(_metrics_row("Overall", metrics["overall"]))
    for cat in CATEGORIES:
        lines.append(_metrics_row(cat.value, metrics["per_category"][cat.value]))
    lines.append("")

    lines.append("## Per quality group (overall across all categories)")
    lines.append("")
    lines.append("| Group | Description | Precision | Recall | F1 | Support | TP | FP | FN |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g in ("A", "B", "C"):
        m = metrics["per_group"][g]["overall"]
        lines.append(
            f"| {g} | {GROUP_DESCRIPTIONS[g]} "
            f"| {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} "
            f"| {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} |"
        )
    lines.append("")

    lines.append("## Per quality group × category (F1)")
    lines.append("")
    lines.append("| Group | NAME | DOB | ADDRESS | EMAIL | PHONE |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for g in ("A", "B", "C"):
        cells = [g]
        for cat in CATEGORIES:
            m = metrics["per_group"][g]["per_category"][cat.value]
            cells.append(f"{m['f1']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    errors = [c for c in report["cases"] if c.get("error")]
    if errors:
        lines.append("## Cases that errored during extraction or detection")
        lines.append("")
        for c in errors:
            lines.append(f"- **{c['case_id']}** ({c['quality_group']}): `{c['error']}`")
        lines.append("")

    lines.append("> Generated by `python -m cv_pseudonymiser.eval.scorer`. "
                 "Per-case predictions and counts are in the accompanying JSON file.")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _metrics_row(label: str, m: dict) -> str:
    return (
        f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} "
        f"| {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} |"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_default_detector(
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    timeout: float,
) -> Detector:
    """Build the production detector — same wiring as the upload endpoint
    (`api/pseudonymise.get_detector`), without the FastAPI scaffolding."""

    import functools  # noqa: PLC0415 (lazy import keeps the test path light)

    from ..services.llm_client import OpenAICompatibleClient
    from ..services.llm_detect import detect_identifiers_via_llm, load_prompt

    client = OpenAICompatibleClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=timeout,
    )
    return functools.partial(
        detect_identifiers_via_llm, client=client, system_prompt=load_prompt()
    )


def _safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate the prototype against the 30-CV synthetic dataset.",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("EVAL_BASE_URL", "http://localhost:11434/v1"),
        help="OpenAI-compatible LLM base URL (default: %(default)s; env: EVAL_BASE_URL)",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("EVAL_MODEL", "gemma4:e4b"),
        help="Model name (default: %(default)s; env: EVAL_MODEL)",
    )
    p.add_argument(
        "--api-key-env",
        default=None,
        help="Name of an environment variable holding the bearer token. Optional.",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="HTTP timeout in seconds (default: %(default)s)",
    )
    p.add_argument(
        "--cases",
        default=None,
        help="Comma-separated case IDs to score (default: all 30). Example: A01,B05,C03",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Path to the JSON report. Default: "
            f"{DEFAULT_RUNS_DIR}/<timestamp>-<model>.json"
        ),
    )
    p.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Path to the markdown summary. Default: same as --out with .md suffix.",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help=f"Ground-truth manifest path (default: {MANIFEST_PATH})",
    )
    p.add_argument(
        "--pdf-dir",
        type=Path,
        default=PDF_DIR,
        help=f"PDF directory (default: {PDF_DIR})",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    api_key: str | None = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(
                f"warning: --api-key-env={args.api_key_env} is not set in the "
                "environment; sending no Authorization header.",
                file=sys.stderr,
            )

    case_filter: set[str] | None = None
    if args.cases:
        case_filter = {c.strip() for c in args.cases.split(",") if c.strip()}

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    out_path = args.out or (
        DEFAULT_RUNS_DIR / f"{timestamp}-{_safe_filename(args.model)}.json"
    )
    md_path = args.markdown_out or out_path.with_suffix(".md")

    print(f"evaluating against {args.manifest}")
    print(f"model={args.model}  base_url={args.base_url}")
    print(f"writing JSON → {out_path}")
    print(f"writing MD   → {md_path}")
    print()

    detect = _build_default_detector(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        timeout=args.timeout,
    )

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.monotonic()

    def _progress(case_id: str, index: int, total: int, status: str) -> None:
        # One line per case; status appears as RUN/DONE/ERR so a scrollback
        # gives a quick overview of where the LLM got stuck.
        tag = {"running": "RUN", "done": "OK ", "error": "ERR"}.get(status, status)
        print(f"  [{index:>2}/{total}] {tag} {case_id}", flush=True)

    case_predictions, metrics, manifest = run_evaluation(
        detect=detect,
        pdf_dir=args.pdf_dir,
        manifest_path=args.manifest,
        case_filter=case_filter,
        on_progress=_progress,
    )

    duration = time.monotonic() - t0
    run_meta = {
        "model": args.model,
        "base_url": args.base_url,
        "prompt_version": read_prompt_version(),
        "started_at": started_at,
        "duration_seconds": round(duration, 2),
        "case_filter": sorted(case_filter) if case_filter else None,
    }

    report = build_report(
        case_predictions=case_predictions,
        metrics=metrics,
        manifest=manifest,
        run_meta=run_meta,
    )
    write_json_report(report, out_path)
    write_markdown_report(report, md_path)

    print()
    overall = metrics["overall"]
    print(
        "overall: "
        f"P={overall['precision']:.3f}  "
        f"R={overall['recall']:.3f}  "
        f"F1={overall['f1']:.3f}  "
        f"(TP={overall['tp']}, FP={overall['fp']}, FN={overall['fn']})"
    )
    error_count = sum(1 for c in case_predictions if c.error is not None)
    if error_count:
        print(f"errors: {error_count} case(s) failed during extract/detect")


if __name__ == "__main__":
    main()


__all__ = [
    "CATEGORIES",
    "CasePrediction",
    "CategoryCount",
    "DATA_DIR",
    "DEFAULT_RUNS_DIR",
    "Detector",
    "MANIFEST_PATH",
    "Metrics",
    "PDF_DIR",
    "aggregate",
    "build_report",
    "main",
    "run_evaluation",
    "score_case",
    "write_json_report",
    "write_markdown_report",
]
