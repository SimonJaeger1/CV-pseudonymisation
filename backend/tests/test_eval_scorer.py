"""Unit tests for the evaluation scorer's pure math.

The LLM, pdfplumber, and on-disk manifests are all stubbed out — these tests
exercise:

* Per-case scoring (TP/FP/FN under set semantics, whitespace normalisation,
  null GT handling).
* Aggregation across cases (per-category, per-group, overall).
* Report assembly (`build_report`) and the `run_evaluation` loop with a
  manifest in a tmp_path and a stub detector.

The live LLM-driven evaluation is opt-in — see
`tests/test_llm_integration.py` for the existing pattern; that work is not
duplicated here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pytest

from cv_pseudonymiser.eval.ground_truth import (
    Case,
    Identifiers,
    write_manifest,
)
from cv_pseudonymiser.eval.scorer import (
    CATEGORIES,
    CasePrediction,
    CategoryCount,
    Metrics,
    aggregate,
    build_report,
    read_prompt_version,
    run_evaluation,
    score_case,
    write_markdown_report,
)
from cv_pseudonymiser.models.entity import EntityType, IdentifierEntity


def _ent(t: EntityType, text: str, start: int = 0, end: int | None = None) -> IdentifierEntity:
    """Convenience constructor — start/end values do not affect scoring."""

    return IdentifierEntity(type=t, text=text, start=start, end=end if end is not None else len(text))


# ---------------------------------------------------------------------------
# score_case
# ---------------------------------------------------------------------------


def test_score_case_perfect_match() -> None:
    expected = Identifiers(
        name="Anna Müller",
        dob="12.03.1991",
        address="Wiener Strasse 5, 1020 Wien",
        email="anna.mueller@example.at",
        phone="+43 660 1234567",
    )
    predictions = [
        _ent(EntityType.NAME, "Anna Müller"),
        _ent(EntityType.DOB, "12.03.1991"),
        _ent(EntityType.ADDRESS, "Wiener Strasse 5, 1020 Wien"),
        _ent(EntityType.EMAIL, "anna.mueller@example.at"),
        _ent(EntityType.PHONE, "+43 660 1234567"),
    ]

    _, _, counts = score_case(expected=expected, predictions=predictions)

    for cat in CATEGORIES:
        assert counts[cat.value] == CategoryCount(tp=1, fp=0, fn=0), cat


def test_score_case_normalises_whitespace() -> None:
    """Layout-induced extra whitespace must not be penalised."""

    expected = Identifiers(
        name="Anna Müller",
        dob=None,
        address="Wiener Strasse 5, 1020 Wien",
        email=None,
        phone=None,
    )
    predictions = [
        # Double spaces → should still match the expected single-space form.
        _ent(EntityType.NAME, "Anna  Müller"),
        # Newline mid-string + leading whitespace → still matches.
        _ent(EntityType.ADDRESS, "Wiener\nStrasse 5,   1020 Wien"),
    ]

    _, expected_out, counts = score_case(expected=expected, predictions=predictions)

    assert counts["NAME"] == CategoryCount(tp=1, fp=0, fn=0)
    assert counts["ADDRESS"] == CategoryCount(tp=1, fp=0, fn=0)
    # Normalised expected leaks into the report so chapter 3.4 can quote it.
    assert expected_out["NAME"] == "Anna Müller"
    assert expected_out["ADDRESS"] == "Wiener Strasse 5, 1020 Wien"


def test_score_case_partial_detection_is_fn_plus_fp() -> None:
    """If the model detects only a substring, exact-match counts FN AND FP."""

    expected = Identifiers(name="Simon Jäger", dob=None, address=None, email=None, phone=None)
    predictions = [_ent(EntityType.NAME, "Simon")]

    _, _, counts = score_case(expected=expected, predictions=predictions)

    assert counts["NAME"] == CategoryCount(tp=0, fp=1, fn=1)


def test_score_case_extra_predictions_are_fp() -> None:
    """Multiple predictions in one category — only the matching one is TP."""

    expected = Identifiers(name="Anna Müller", dob=None, address=None, email=None, phone=None)
    predictions = [
        _ent(EntityType.NAME, "Anna Müller"),
        _ent(EntityType.NAME, "Lara Huber"),  # spurious second name
    ]

    _, _, counts = score_case(expected=expected, predictions=predictions)

    assert counts["NAME"] == CategoryCount(tp=1, fp=1, fn=0)


def test_score_case_duplicate_predictions_collapse() -> None:
    """The LLM saying the same name twice must count as one prediction."""

    expected = Identifiers(name="Anna Müller", dob=None, address=None, email=None, phone=None)
    predictions = [
        _ent(EntityType.NAME, "Anna Müller"),
        _ent(EntityType.NAME, "Anna  Müller"),  # whitespace-equivalent
    ]

    _, _, counts = score_case(expected=expected, predictions=predictions)

    assert counts["NAME"] == CategoryCount(tp=1, fp=0, fn=0)


def test_score_case_null_gt_with_no_prediction_is_zero() -> None:
    expected = Identifiers(name=None, dob=None, address=None, email=None, phone=None)
    predictions: list[IdentifierEntity] = []

    _, _, counts = score_case(expected=expected, predictions=predictions)

    for cat in CATEGORIES:
        assert counts[cat.value] == CategoryCount(), cat


def test_score_case_null_gt_with_prediction_is_fp() -> None:
    """Group B has fully-missing fields — predicting one is a false positive."""

    expected = Identifiers(name="Anna Müller", dob=None, address=None, email=None, phone=None)
    predictions = [
        _ent(EntityType.NAME, "Anna Müller"),
        # DOB-shaped distractor that the LLM mistakes for a birthdate.
        _ent(EntityType.DOB, "01.01.2020"),
    ]

    _, _, counts = score_case(expected=expected, predictions=predictions)

    assert counts["NAME"] == CategoryCount(tp=1, fp=0, fn=0)
    assert counts["DOB"] == CategoryCount(tp=0, fp=1, fn=0)


def test_score_case_missing_prediction_with_present_gt_is_fn() -> None:
    expected = Identifiers(name="Anna Müller", dob="12.03.1991", address=None, email=None, phone=None)
    predictions = [_ent(EntityType.NAME, "Anna Müller")]

    _, _, counts = score_case(expected=expected, predictions=predictions)

    assert counts["NAME"] == CategoryCount(tp=1, fp=0, fn=0)
    assert counts["DOB"] == CategoryCount(tp=0, fp=0, fn=1)


def test_score_case_predicted_list_is_sorted_and_deduped() -> None:
    """Per-case report must surface deterministic predicted-text lists."""

    expected = Identifiers(name=None, dob=None, address=None, email=None, phone=None)
    predictions = [
        _ent(EntityType.PHONE, "+43 660 1234567"),
        _ent(EntityType.PHONE, "+43 660 9999999"),
        _ent(EntityType.PHONE, "+43 660 1234567"),  # duplicate
    ]

    predicted_out, _, _ = score_case(expected=expected, predictions=predictions)

    assert predicted_out["PHONE"] == ["+43 660 1234567", "+43 660 9999999"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_metrics_from_counts_basic() -> None:
    m = Metrics.from_counts(CategoryCount(tp=8, fp=2, fn=2))
    assert m.precision == pytest.approx(0.8)
    assert m.recall == pytest.approx(0.8)
    assert m.f1 == pytest.approx(0.8)
    assert m.support == 10


def test_metrics_zero_support_is_zero_not_nan() -> None:
    m = Metrics.from_counts(CategoryCount())
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0
    assert m.support == 0


def test_metrics_only_fp_yields_zero_precision_and_zero_f1() -> None:
    m = Metrics.from_counts(CategoryCount(tp=0, fp=3, fn=0))
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def _make_case(
    case_id: str,
    group: str,
    counts_by_cat: dict[str, CategoryCount],
    *,
    expected: dict[str, str | None] | None = None,
    error: str | None = None,
) -> CasePrediction:
    full_counts = {cat.value: CategoryCount() for cat in CATEGORIES}
    full_counts.update(counts_by_cat)
    return CasePrediction(
        case_id=case_id,
        quality_group=group,
        notes="",
        extracted_chars=100,
        predicted={cat.value: [] for cat in CATEGORIES},
        expected=expected or {cat.value: None for cat in CATEGORIES},
        counts=full_counts,
        error=error,
    )


def test_aggregate_sums_per_category_and_group_and_overall() -> None:
    cases = [
        _make_case("A01", "A", {"NAME": CategoryCount(tp=1)}),
        _make_case("A02", "A", {"NAME": CategoryCount(tp=1), "DOB": CategoryCount(fn=1)}),
        _make_case("B01", "B", {"NAME": CategoryCount(fp=1, fn=1)}),
        _make_case("C01", "C", {"EMAIL": CategoryCount(tp=1)}),
    ]

    metrics = aggregate(cases)

    assert metrics["per_category"]["NAME"]["tp"] == 2
    assert metrics["per_category"]["NAME"]["fp"] == 1
    assert metrics["per_category"]["NAME"]["fn"] == 1
    assert metrics["per_category"]["DOB"]["fn"] == 1
    assert metrics["per_category"]["EMAIL"]["tp"] == 1

    assert metrics["per_group"]["A"]["overall"]["tp"] == 2
    assert metrics["per_group"]["A"]["overall"]["fn"] == 1
    assert metrics["per_group"]["B"]["overall"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 1,
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }
    assert metrics["per_group"]["C"]["overall"]["tp"] == 1

    assert metrics["overall"]["tp"] == 3
    assert metrics["overall"]["fp"] == 1
    assert metrics["overall"]["fn"] == 2


def test_aggregate_errored_case_charges_fn_for_present_gt_only() -> None:
    """An extract/detect error must not retroactively invent FPs out of thin
    air — only the fields that *would* have counted (non-null GT) become FN.
    """

    case = _make_case(
        "A01",
        "A",
        {},
        expected={"NAME": "Anna Müller", "DOB": None, "ADDRESS": None, "EMAIL": None, "PHONE": None},
        error="LLMConnectionError: timeout",
    )

    metrics = aggregate([case])

    assert metrics["per_category"]["NAME"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 1,
        "tp": 0,
        "fp": 0,
        "fn": 1,
    }
    # No phantom FPs/FNs in the other categories.
    for cat in ("DOB", "ADDRESS", "EMAIL", "PHONE"):
        assert metrics["per_category"][cat]["tp"] == 0
        assert metrics["per_category"][cat]["fp"] == 0
        assert metrics["per_category"][cat]["fn"] == 0


# ---------------------------------------------------------------------------
# run_evaluation + build_report
# ---------------------------------------------------------------------------


def _write_minimal_manifest(tmp_path: Path) -> Path:
    """Three-case mini-manifest covering A/B/C — enough for the loop test."""

    cases = [
        Case(
            id="A01",
            quality_group="A",
            notes="A complete",
            identifiers=Identifiers(
                name="Anna Müller",
                dob="12.03.1991",
                address="Wiener Strasse 5, 1020 Wien",
                email="anna.mueller@example.at",
                phone="+43 660 1234567",
            ),
        ),
        Case(
            id="B01",
            quality_group="B",
            notes="B incomplete (no DOB)",
            identifiers=Identifiers(
                name="Lukas Bauer",
                dob=None,
                address="Mariahilfer Strasse 1, 1070 Wien",
                email="lukas.bauer@example.at",
                phone="+43 664 9876543",
            ),
        ),
        Case(
            id="C01",
            quality_group="C",
            notes="C unusual layout",
            identifiers=Identifiers(
                name="Sophie Hofer",
                dob="04.11.1993",
                address="Linzer Strasse 17, 4020 Linz",
                email="sophie.hofer@example.at",
                phone="+43 660 2233445",
            ),
        ),
    ]
    manifest_path = tmp_path / "ground_truth.json"
    write_manifest(cases, manifest_path, generated_at="2026-04-28")
    return manifest_path


def _stub_detector(text: str) -> list[IdentifierEntity]:
    """A deterministic detector keyed on the case_id embedded in the text.

    `extract_text_fn` below returns "<case_id>" — this lets each case have its
    own scripted detector behaviour without needing a real LLM or PDFs.
    """

    case_id = text.strip()
    if case_id == "A01":
        # Perfect detection.
        return [
            _ent(EntityType.NAME, "Anna Müller"),
            _ent(EntityType.DOB, "12.03.1991"),
            _ent(EntityType.ADDRESS, "Wiener Strasse 5, 1020 Wien"),
            _ent(EntityType.EMAIL, "anna.mueller@example.at"),
            _ent(EntityType.PHONE, "+43 660 1234567"),
        ]
    if case_id == "B01":
        # Misses NAME ("Bauer" only — partial), correctly skips DOB,
        # gets ADDRESS+EMAIL+PHONE right.
        return [
            _ent(EntityType.NAME, "Bauer"),
            _ent(EntityType.ADDRESS, "Mariahilfer Strasse 1, 1070 Wien"),
            _ent(EntityType.EMAIL, "lukas.bauer@example.at"),
            _ent(EntityType.PHONE, "+43 664 9876543"),
        ]
    if case_id == "C01":
        # Hallucinates an extra phone, otherwise correct.
        return [
            _ent(EntityType.NAME, "Sophie Hofer"),
            _ent(EntityType.DOB, "04.11.1993"),
            _ent(EntityType.ADDRESS, "Linzer Strasse 17, 4020 Linz"),
            _ent(EntityType.EMAIL, "sophie.hofer@example.at"),
            _ent(EntityType.PHONE, "+43 660 2233445"),
            _ent(EntityType.PHONE, "+43 660 0000000"),  # spurious
        ]
    raise AssertionError(f"unexpected case_id {case_id!r}")


def test_run_evaluation_end_to_end_no_llm(tmp_path: Path) -> None:
    manifest_path = _write_minimal_manifest(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()  # not actually read because we override extract_text_fn

    progress: list[tuple[str, int, int, str]] = []

    def _extract(p: Path) -> str:
        # Use the case ID from the filename; the stub detector keys on it.
        return p.stem

    cases, metrics, manifest = run_evaluation(
        detect=_stub_detector,
        pdf_dir=pdf_dir,
        manifest_path=manifest_path,
        extract_text_fn=_extract,
        on_progress=lambda *args: progress.append(args),
    )

    # Three cases, six progress events total (running + done per case).
    assert [c.case_id for c in cases] == ["A01", "B01", "C01"]
    assert len([p for p in progress if p[3] == "done"]) == 3
    assert all(p[3] != "error" for p in progress)

    # A01 — perfect; B01 — partial NAME (FN+FP) plus null DOB correct; C01 —
    # spurious phone. Hand-calculated overall counts:
    #   TP per category over all cases: NAME=2, DOB=2, ADDRESS=3, EMAIL=3, PHONE=3 → 13
    #   FP: NAME=1 (B01 "Bauer"), PHONE=1 (C01 hallucination) → 2
    #   FN: NAME=1 (B01) → 1
    overall = metrics["overall"]
    assert overall["tp"] == 13
    assert overall["fp"] == 2
    assert overall["fn"] == 1

    assert metrics["per_category"]["NAME"]["tp"] == 2
    assert metrics["per_category"]["NAME"]["fp"] == 1
    assert metrics["per_category"]["NAME"]["fn"] == 1
    assert metrics["per_category"]["DOB"]["tp"] == 2
    assert metrics["per_category"]["DOB"]["fp"] == 0
    assert metrics["per_category"]["DOB"]["fn"] == 0
    assert metrics["per_category"]["PHONE"]["fp"] == 1

    # Per-group: B has the only NAME failure.
    assert metrics["per_group"]["A"]["overall"]["fp"] == 0
    assert metrics["per_group"]["A"]["overall"]["fn"] == 0
    assert metrics["per_group"]["B"]["per_category"]["NAME"]["tp"] == 0
    assert metrics["per_group"]["B"]["per_category"]["NAME"]["fp"] == 1
    assert metrics["per_group"]["B"]["per_category"]["NAME"]["fn"] == 1
    # B's null-DOB GT means an empty prediction is a clean zero (no FP/FN).
    assert metrics["per_group"]["B"]["per_category"]["DOB"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }


def test_run_evaluation_case_filter(tmp_path: Path) -> None:
    manifest_path = _write_minimal_manifest(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    cases, metrics, _ = run_evaluation(
        detect=_stub_detector,
        pdf_dir=pdf_dir,
        manifest_path=manifest_path,
        extract_text_fn=lambda p: p.stem,
        case_filter={"A01"},
    )

    assert [c.case_id for c in cases] == ["A01"]
    assert metrics["overall"]["tp"] == 5  # five identifiers, all matched
    assert metrics["overall"]["fp"] == 0
    assert metrics["overall"]["fn"] == 0


def test_run_evaluation_records_extract_errors(tmp_path: Path) -> None:
    manifest_path = _write_minimal_manifest(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    def _extract_raising(p: Path) -> str:
        if p.stem == "B01":
            raise RuntimeError("boom")
        return p.stem

    cases, metrics, _ = run_evaluation(
        detect=_stub_detector,
        pdf_dir=pdf_dir,
        manifest_path=manifest_path,
        extract_text_fn=_extract_raising,
    )

    b01 = next(c for c in cases if c.case_id == "B01")
    assert b01.error is not None
    assert "RuntimeError" in b01.error

    # B01 has 4 non-null GT fields → 4 FNs charged to the aggregate.
    assert metrics["per_group"]["B"]["overall"]["fn"] == 4
    # No spurious FPs from a case that never produced predictions.
    assert metrics["per_group"]["B"]["overall"]["fp"] == 0


def test_build_report_round_trips_through_json(tmp_path: Path) -> None:
    manifest_path = _write_minimal_manifest(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    case_predictions, metrics, manifest = run_evaluation(
        detect=_stub_detector,
        pdf_dir=pdf_dir,
        manifest_path=manifest_path,
        extract_text_fn=lambda p: p.stem,
    )

    report = build_report(
        case_predictions=case_predictions,
        metrics=metrics,
        manifest=manifest,
        run_meta={"model": "stub", "base_url": "http://test/v1", "started_at": "now", "duration_seconds": 0.1, "case_filter": None},
    )

    # Must serialise cleanly — non-ASCII case values (Müller) survive.
    encoded = json.dumps(report, ensure_ascii=False)
    assert "Müller" in encoded
    decoded = json.loads(encoded)
    assert decoded["dataset"]["case_count"] == 3
    assert decoded["dataset"]["scored_case_count"] == 3
    assert decoded["metrics"]["overall"]["tp"] == 13
    assert {c["case_id"] for c in decoded["cases"]} == {"A01", "B01", "C01"}


# ---------------------------------------------------------------------------
# Prompt-version provenance
# ---------------------------------------------------------------------------


def test_read_prompt_version_matches_active_prompt() -> None:
    """The scorer's run metadata must record which prompt drove a run.
    The current prompt header reads ``# Version: 3`` (after the v2 → v3
    broadening of academic-title coverage). If the file is bumped, this
    test pins us to update the expectation deliberately rather than
    letting an unrecorded version drift into chapter 3.4 numbers.
    """

    assert read_prompt_version() == "3"


def test_markdown_report_renders_prompt_version_when_present(tmp_path: Path) -> None:
    """The Markdown summary must surface ``prompt_version`` so the
    chapter-3.4 reader sees which prompt produced the F1 numbers without
    having to open the JSON.
    """

    manifest_path = _write_minimal_manifest(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    case_predictions, metrics, manifest = run_evaluation(
        detect=_stub_detector,
        pdf_dir=pdf_dir,
        manifest_path=manifest_path,
        extract_text_fn=lambda p: p.stem,
    )

    report = build_report(
        case_predictions=case_predictions,
        metrics=metrics,
        manifest=manifest,
        run_meta={
            "model": "stub",
            "base_url": "http://test/v1",
            "prompt_version": "2",
            "started_at": "2026-05-08T00:00:00+00:00",
            "duration_seconds": 0.1,
            "case_filter": None,
        },
    )

    md_path = tmp_path / "report.md"
    write_markdown_report(report, md_path)
    md = md_path.read_text(encoding="utf-8")
    assert "**Prompt version:** v2" in md


def test_markdown_report_omits_prompt_version_line_when_absent(tmp_path: Path) -> None:
    """Backwards-compat: legacy reports without a ``prompt_version`` key
    in run_meta must still render — the version line is just omitted
    rather than printed as ``vNone``."""

    manifest_path = _write_minimal_manifest(tmp_path)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    case_predictions, metrics, manifest = run_evaluation(
        detect=_stub_detector,
        pdf_dir=pdf_dir,
        manifest_path=manifest_path,
        extract_text_fn=lambda p: p.stem,
    )

    report = build_report(
        case_predictions=case_predictions,
        metrics=metrics,
        manifest=manifest,
        run_meta={"model": "stub", "base_url": "http://test/v1", "started_at": "now", "duration_seconds": 0.1, "case_filter": None},
    )

    md_path = tmp_path / "report.md"
    write_markdown_report(report, md_path)
    md = md_path.read_text(encoding="utf-8")
    assert "Prompt version" not in md
    assert "vNone" not in md
