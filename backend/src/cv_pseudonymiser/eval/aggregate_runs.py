"""Aggregate multiple evaluation runs into mean ± std metrics.

Reads N JSON reports produced by :mod:`cv_pseudonymiser.eval.scorer` and
computes mean and sample (N-1) standard deviation across runs for each
precision, recall, and F1 cell — overall, per category, per group, and
per group × category. A single LLM run is one sample from a distribution;
five runs give the "how stable is this number?" answer.

The aggregation math, the discovery/validation layer, and the CLI / report
writers are kept separate so the math can be unit-tested without touching
the file system — mirroring ``scorer.py``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# Same DEFAULT_RUNS_DIR as scorer.py — parents[4] = app/, then data/eval/.
DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "eval"
DEFAULT_RUNS_DIR = DATA_DIR / "runs"

# Metric names we aggregate stochastically (mean ± std across runs).
_FLOAT_METRICS: tuple[str, ...] = ("precision", "recall", "f1")

# Counts we report as means alongside the float metrics. tp/fp/fn vary across
# runs (same as the float metrics), but they're auxiliary — the float
# metrics carry the headline. Mean only, no std (the values list is
# preserved if you need to recompute).
_INT_METRICS: tuple[str, ...] = ("tp", "fp", "fn")

CATEGORIES: tuple[str, ...] = ("NAME", "DOB", "ADDRESS", "EMAIL", "PHONE")
GROUPS: tuple[str, ...] = ("A", "B", "C")

# Files starting with this prefix are previous aggregator outputs — skip
# them in `discover_runs` so re-running the aggregator does not recursively
# fold its own output back in.
AGGREGATE_PREFIX = "aggregate-"


# ---------------------------------------------------------------------------
# Pure aggregation math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FloatStats:
    """Mean / sample std / n / raw values for one metric across runs."""

    mean: float
    std: float
    n: int
    values: tuple[float, ...]


def aggregate_metric(values: Iterable[float]) -> FloatStats:
    """Compute mean and (sample, N-1) std for a list of measurements.

    Convention is **sample** standard deviation because the runs are a
    sample from the distribution of "all possible runs" of the LLM, not
    the population itself. ``statistics.stdev`` raises on ``n=1``; we
    return ``std=0.0`` instead so the caller can format the cell as a
    point estimate without special-casing.
    """

    vals = tuple(values)
    if not vals:
        raise ValueError("aggregate_metric requires at least one value")
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return FloatStats(mean=mean, std=std, n=len(vals), values=vals)


def _aggregate_cell(cells: list[dict]) -> dict:
    """Aggregate a list of metric cells (each carrying p/r/f1/support/tp/fp/fn).

    ``support`` is invariant across runs (same ground truth) — we assert
    this and surface a single integer. A varying support indicates the
    runs are scoring different datasets and aggregation would be
    meaningless, so we refuse.
    """

    out: dict[str, Any] = {}
    for key in _FLOAT_METRICS:
        stats = aggregate_metric(c[key] for c in cells)
        out[key] = {
            "mean": round(stats.mean, 4),
            "std": round(stats.std, 4),
            "n": stats.n,
            "values": [round(v, 4) for v in stats.values],
        }
    for key in _INT_METRICS:
        stats = aggregate_metric(float(c[key]) for c in cells)
        out[f"{key}_mean"] = round(stats.mean, 2)
        out[f"{key}_values"] = [int(v) for v in stats.values]
    supports = {c["support"] for c in cells}
    if len(supports) != 1:
        raise ValueError(
            f"support varies across runs ({sorted(supports)!r}); "
            "the ground truth must be identical across aggregated runs"
        )
    out["support"] = next(iter(supports))
    return out


def aggregate_metrics(reports: list[dict]) -> dict:
    """Roll N report ``metrics`` blocks into one aggregated ``metrics`` block.

    Output mirrors the input shape (``overall``, ``per_category``,
    ``per_group`` × ``per_category``) but each cell becomes
    ``{precision, recall, f1}`` → ``{mean, std, n, values}`` plus
    ``tp_mean / fp_mean / fn_mean`` and ``support``.
    """

    if not reports:
        raise ValueError("aggregate_metrics requires at least one report")
    overall = _aggregate_cell([r["metrics"]["overall"] for r in reports])
    per_category = {
        cat: _aggregate_cell([r["metrics"]["per_category"][cat] for r in reports])
        for cat in CATEGORIES
    }
    per_group = {
        g: {
            "overall": _aggregate_cell(
                [r["metrics"]["per_group"][g]["overall"] for r in reports]
            ),
            "per_category": {
                cat: _aggregate_cell(
                    [r["metrics"]["per_group"][g]["per_category"][cat] for r in reports]
                )
                for cat in CATEGORIES
            },
        }
        for g in GROUPS
    }
    return {
        "overall": overall,
        "per_category": per_category,
        "per_group": per_group,
    }


# ---------------------------------------------------------------------------
# Discovery + validation
# ---------------------------------------------------------------------------


def discover_runs(
    runs_dir: Path,
    *,
    model: str | None = None,
) -> list[Path]:
    """Find scorer JSON reports in ``runs_dir``.

    Skips any file whose name starts with :data:`AGGREGATE_PREFIX` so we
    don't recursively aggregate previous aggregates. If ``model`` is
    given, only reports whose ``run.model`` equals it are returned.
    Files that fail to parse as JSON are silently skipped — the run
    folder is auto-maintained so a partially-written file should not
    block the rest of the aggregation.
    """

    if not runs_dir.is_dir():
        return []
    matches: list[Path] = []
    for p in sorted(runs_dir.glob("*.json")):
        if p.name.startswith(AGGREGATE_PREFIX):
            continue
        if model is not None:
            try:
                report = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if report.get("run", {}).get("model") != model:
                continue
        matches.append(p)
    return matches


def load_runs(
    paths: list[Path],
    *,
    allow_mixed: bool = False,
) -> tuple[list[dict], dict]:
    """Load N reports and return ``(reports, common_metadata)``.

    Refuses to aggregate runs with different ``model`` or
    ``prompt_version`` unless ``allow_mixed=True`` — averaging across
    incompatible runs would silently produce nonsense numbers. The escape
    hatch is there for the rare case where a reviewer explicitly asks
    for a cross-comparison.
    """

    if not paths:
        raise ValueError("no runs to load")

    reports: list[dict] = []
    for p in paths:
        try:
            reports.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not load {p}: {exc}") from exc

    models = {r["run"]["model"] for r in reports}
    prompt_versions = {r["run"].get("prompt_version") for r in reports}

    if not allow_mixed:
        if len(models) > 1:
            raise ValueError(
                f"runs have mixed models {sorted(models)!r}; "
                "use --allow-mixed to override"
            )
        if len(prompt_versions) > 1:
            non_null = sorted(v for v in prompt_versions if v is not None)
            raise ValueError(
                f"runs have mixed prompt versions {non_null!r}; "
                "use --allow-mixed to override"
            )

    common = {
        "model": next(iter(models)) if len(models) == 1 else sorted(models),
        "prompt_version": (
            next(iter(prompt_versions))
            if len(prompt_versions) == 1
            else sorted(v for v in prompt_versions if v is not None)
        ),
        "n_runs": len(reports),
    }
    return reports, common


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_aggregate_report(
    *,
    reports: list[dict],
    paths: list[Path],
    metrics: dict,
    common: dict,
    aggregated_at: str,
) -> dict:
    """Assemble the JSON aggregate report body.

    Surfaces a per-run table so a reader can see the spread of overall F1
    that produced the aggregated number — the variance is the point of
    the whole exercise.
    """

    return {
        "aggregated_at": aggregated_at,
        "common": common,
        "runs": [
            {
                "path": str(p),
                "started_at": r["run"].get("started_at"),
                "duration_seconds": r["run"].get("duration_seconds"),
                "model": r["run"].get("model"),
                "prompt_version": r["run"].get("prompt_version"),
                "overall_f1": r["metrics"]["overall"]["f1"],
            }
            for p, r in zip(paths, reports)
        ],
        "metrics": metrics,
    }


def write_json_aggregate(report: dict, path: Path) -> None:
    """Atomic write of the JSON aggregate (temp file + rename)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _fmt_cell(cell: dict) -> tuple[str, str, str]:
    """Return (P, R, F1) strings as 'mean ± std' or 'mean' when n=1."""

    rows: list[str] = []
    for key in _FLOAT_METRICS:
        m = cell[key]["mean"]
        s = cell[key]["std"]
        n = cell[key]["n"]
        rows.append(f"{m:.3f} ± {s:.3f}" if n >= 2 else f"{m:.3f}")
    return rows[0], rows[1], rows[2]


def write_markdown_aggregate(report: dict, path: Path) -> None:
    """Write the thesis-ready markdown summary.

    Mirrors the three tables in :func:`scorer.write_markdown_report` so
    the chapter-3.4 layout is consistent — precision/recall/F1 cells
    become ``mean ± std`` (or just ``mean`` when N=1). A per-run F1
    table at the bottom shows the underlying spread.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    common = report.get("common", {})
    runs = report.get("runs", [])
    n = common.get("n_runs", len(runs))

    lines: list[str] = []
    lines.append(f"# CV pseudonymiser — aggregated evaluation results (N = {n} runs)")
    lines.append("")
    lines.append(f"- **Model:** `{common.get('model', '')}`")
    pv = common.get("prompt_version")
    if pv is not None and pv != []:
        lines.append(f"- **Prompt version:** v{pv}")
    lines.append(f"- **Aggregated at:** {report.get('aggregated_at', '')}")
    lines.append(f"- **Source runs:** {n}")
    lines.append("- **Std convention:** sample standard deviation (denominator N − 1).")
    lines.append("")

    metrics = report["metrics"]

    lines.append("## Overall and per category (mean ± std across runs)")
    lines.append("")
    lines.append("| Category | Precision | Recall | F1 | Support |")
    lines.append("|---|---:|---:|---:|---:|")
    p, r, f = _fmt_cell(metrics["overall"])
    lines.append(f"| Overall | {p} | {r} | {f} | {metrics['overall']['support']} |")
    for cat in CATEGORIES:
        cell = metrics["per_category"][cat]
        p, r, f = _fmt_cell(cell)
        lines.append(f"| {cat} | {p} | {r} | {f} | {cell['support']} |")
    lines.append("")

    lines.append("## Per quality group (overall across all categories)")
    lines.append("")
    lines.append("| Group | Precision | Recall | F1 | Support |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in GROUPS:
        cell = metrics["per_group"][g]["overall"]
        p, r, f = _fmt_cell(cell)
        lines.append(f"| {g} | {p} | {r} | {f} | {cell['support']} |")
    lines.append("")

    lines.append("## Per quality group × category (F1 mean ± std)")
    lines.append("")
    lines.append("| Group | NAME | DOB | ADDRESS | EMAIL | PHONE |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for g in GROUPS:
        cells = [g]
        for cat in CATEGORIES:
            cell = metrics["per_group"][g]["per_category"][cat]
            _, _, f = _fmt_cell(cell)
            cells.append(f)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Per-run overall F1 (variance source)")
    lines.append("")
    lines.append("| Run | Started | Duration (s) | Overall F1 |")
    lines.append("|---|---|---:|---:|")
    for run in runs:
        started = run.get("started_at", "")
        dur = run.get("duration_seconds", 0)
        f1 = run.get("overall_f1", 0)
        lines.append(
            f"| `{Path(run['path']).name}` | {started} | {dur:.1f} | {f1:.3f} |"
        )
    lines.append("")
    lines.append(
        "> Generated by `python -m cv_pseudonymiser.eval.aggregate_runs`. "
        "Per-run JSON reports remain the authoritative raw evidence."
    )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Aggregate N evaluation runs (scorer JSONs) into mean ± std "
            "metrics for chapter 3.4."
        ),
    )
    p.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"Directory of scorer JSON reports (default: {DEFAULT_RUNS_DIR})",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Restrict aggregation to runs whose run.model equals this string.",
    )
    p.add_argument(
        "--paths",
        default=None,
        help=(
            "Comma-separated explicit list of report JSON paths "
            "(overrides --runs-dir/--model)."
        ),
    )
    p.add_argument(
        "--allow-mixed",
        action="store_true",
        help="Allow runs with different model or prompt_version to be aggregated.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Path to the JSON aggregate report. Default: "
            f"{DEFAULT_RUNS_DIR}/{AGGREGATE_PREFIX}<timestamp>-<model>.json"
        ),
    )
    p.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Path to the markdown aggregate. Default: same as --out with .md suffix.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if args.paths:
        paths = [Path(p.strip()) for p in args.paths.split(",") if p.strip()]
    else:
        paths = discover_runs(args.runs_dir, model=args.model)

    if not paths:
        msg = f"no runs found in {args.runs_dir}"
        if args.model:
            msg += f" matching model={args.model!r}"
        print(msg, file=sys.stderr)
        sys.exit(1)

    print(f"aggregating {len(paths)} run(s):")
    for p in paths:
        print(f"  {p}")

    reports, common = load_runs(paths, allow_mixed=args.allow_mixed)
    metrics = aggregate_metrics(reports)

    aggregated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    model_for_filename = (
        common["model"] if isinstance(common["model"], str) else "mixed"
    )
    out_path = args.out or (
        args.runs_dir
        / f"{AGGREGATE_PREFIX}{timestamp}-{_safe_filename(model_for_filename)}.json"
    )
    md_path = args.markdown_out or out_path.with_suffix(".md")

    report = build_aggregate_report(
        reports=reports,
        paths=paths,
        metrics=metrics,
        common=common,
        aggregated_at=aggregated_at,
    )
    write_json_aggregate(report, out_path)
    write_markdown_aggregate(report, md_path)

    print()
    print(f"wrote JSON → {out_path}")
    print(f"wrote MD   → {md_path}")
    print()
    overall = metrics["overall"]
    p_mean = overall["precision"]["mean"]
    p_std = overall["precision"]["std"]
    r_mean = overall["recall"]["mean"]
    r_std = overall["recall"]["std"]
    f_mean = overall["f1"]["mean"]
    f_std = overall["f1"]["std"]
    n_runs = overall["f1"]["n"]
    if n_runs >= 2:
        print(
            f"overall (N={n_runs}): "
            f"P={p_mean:.3f}±{p_std:.3f}  "
            f"R={r_mean:.3f}±{r_std:.3f}  "
            f"F1={f_mean:.3f}±{f_std:.3f}"
        )
    else:
        print(
            f"overall (N=1): "
            f"P={p_mean:.3f}  R={r_mean:.3f}  F1={f_mean:.3f}"
        )


if __name__ == "__main__":
    main()


__all__ = [
    "AGGREGATE_PREFIX",
    "CATEGORIES",
    "DATA_DIR",
    "DEFAULT_RUNS_DIR",
    "FloatStats",
    "GROUPS",
    "aggregate_metric",
    "aggregate_metrics",
    "build_aggregate_report",
    "discover_runs",
    "load_runs",
    "main",
    "write_json_aggregate",
    "write_markdown_aggregate",
]
