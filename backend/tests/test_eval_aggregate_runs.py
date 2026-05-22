"""Unit tests for the multi-run aggregator.

Same test style as ``test_eval_scorer.py``: pure-math tests with
hand-calculated expected values, plus end-to-end CLI tests using
``tmp_path`` fixtures and no real LLM/PDFs.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

from cv_pseudonymiser.eval.aggregate_runs import (
    AGGREGATE_PREFIX,
    CATEGORIES,
    GROUPS,
    aggregate_metric,
    aggregate_metrics,
    build_aggregate_report,
    discover_runs,
    load_runs,
    main,
    write_markdown_aggregate,
)


# ---------------------------------------------------------------------------
# Helper: synthetic scorer-shaped report
# ---------------------------------------------------------------------------


def _cell(
    precision: float,
    recall: float,
    f1: float,
    support: int = 10,
    tp: int = 0,
    fp: int = 0,
    fn: int = 0,
) -> dict:
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _make_report(
    *,
    model: str = "gemma4:e4b",
    prompt_version: str | None = "3",
    overall: dict | None = None,
    started_at: str = "2026-05-10T00:00:00+00:00",
    duration: float = 60.0,
) -> dict:
    overall = overall or _cell(0.9, 0.9, 0.9, support=25, tp=20, fp=2, fn=2)
    cat_cell = _cell(0.95, 0.95, 0.95, support=5, tp=4, fp=1, fn=1)
    group_cell = _cell(0.92, 0.92, 0.92, support=10, tp=9, fp=1, fn=1)
    return {
        "run": {
            "model": model,
            "base_url": "http://test/v1",
            "prompt_version": prompt_version,
            "started_at": started_at,
            "duration_seconds": duration,
            "case_filter": None,
        },
        "dataset": {
            "schema_version": 1,
            "case_count": 30,
            "scored_case_count": 30,
        },
        "metrics": {
            "overall": overall,
            "per_category": {cat: dict(cat_cell) for cat in CATEGORIES},
            "per_group": {
                g: {
                    "overall": dict(group_cell),
                    "per_category": {cat: dict(cat_cell) for cat in CATEGORIES},
                }
                for g in GROUPS
            },
        },
        "cases": [],
    }


# ---------------------------------------------------------------------------
# aggregate_metric — pure math
# ---------------------------------------------------------------------------


def test_aggregate_metric_basic_three_runs() -> None:
    stats = aggregate_metric([0.90, 0.92, 0.94])
    assert stats.mean == pytest.approx(0.92)
    # Sample std: sqrt((0.02^2 + 0 + 0.02^2) / (3-1)) = sqrt(0.0004) = 0.02
    assert stats.std == pytest.approx(0.02)
    assert stats.n == 3
    assert stats.values == (0.90, 0.92, 0.94)


def test_aggregate_metric_uses_sample_std_not_population() -> None:
    """Convention is sample std (denominator N-1) — population std would be
    ~0.0163, sample std is 0.02 for this input."""

    stats = aggregate_metric([0.90, 0.92, 0.94])
    assert stats.std == pytest.approx(statistics.stdev([0.90, 0.92, 0.94]))


def test_aggregate_metric_single_run_returns_zero_std() -> None:
    """``statistics.stdev`` raises with n=1; we return 0.0 instead so the
    caller can format the cell as a point estimate without special-casing."""

    stats = aggregate_metric([0.85])
    assert stats.mean == pytest.approx(0.85)
    assert stats.std == 0.0
    assert stats.n == 1


def test_aggregate_metric_two_runs() -> None:
    """Sample std with N=2: |a-b| / sqrt(2)."""

    stats = aggregate_metric([0.80, 1.00])
    assert stats.mean == pytest.approx(0.90)
    assert stats.std == pytest.approx(0.20 / math.sqrt(2))


def test_aggregate_metric_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_metric([])


# ---------------------------------------------------------------------------
# aggregate_metrics — full nested rollup
# ---------------------------------------------------------------------------


def test_aggregate_metrics_overall_mean_and_std() -> None:
    r1 = _make_report(overall=_cell(0.90, 0.90, 0.90, support=25))
    r2 = _make_report(overall=_cell(0.92, 0.92, 0.92, support=25))
    r3 = _make_report(overall=_cell(0.94, 0.94, 0.94, support=25))

    metrics = aggregate_metrics([r1, r2, r3])

    overall = metrics["overall"]
    assert overall["precision"]["mean"] == pytest.approx(0.92)
    assert overall["precision"]["std"] == pytest.approx(0.02)
    assert overall["precision"]["n"] == 3
    assert overall["precision"]["values"] == [0.90, 0.92, 0.94]
    assert overall["support"] == 25


def test_aggregate_metrics_rejects_varying_support() -> None:
    """Support is the count of expected positives — it MUST be invariant
    across runs (same ground truth). A varying support indicates the runs
    are scoring different datasets and aggregation would be meaningless."""

    r1 = _make_report(overall=_cell(0.9, 0.9, 0.9, support=25))
    r2 = _make_report(overall=_cell(0.9, 0.9, 0.9, support=24))  # mismatch
    with pytest.raises(ValueError, match="support varies"):
        aggregate_metrics([r1, r2])


def test_aggregate_metrics_preserves_full_structure() -> None:
    reports = [_make_report() for _ in range(3)]
    metrics = aggregate_metrics(reports)
    assert "overall" in metrics
    assert set(metrics["per_category"].keys()) == set(CATEGORIES)
    assert set(metrics["per_group"].keys()) == set(GROUPS)
    for g in GROUPS:
        assert "overall" in metrics["per_group"][g]
        assert set(metrics["per_group"][g]["per_category"].keys()) == set(CATEGORIES)


def test_aggregate_metrics_includes_count_means() -> None:
    """tp/fp/fn are reported as means alongside the float metrics."""

    r1 = _make_report(overall=_cell(0.9, 0.9, 0.9, support=25, tp=20, fp=2, fn=2))
    r2 = _make_report(overall=_cell(0.9, 0.9, 0.9, support=25, tp=22, fp=1, fn=1))
    metrics = aggregate_metrics([r1, r2])
    assert metrics["overall"]["tp_mean"] == pytest.approx(21.0)
    assert metrics["overall"]["fp_mean"] == pytest.approx(1.5)
    assert metrics["overall"]["fn_mean"] == pytest.approx(1.5)


def test_aggregate_metrics_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_metrics([])


# ---------------------------------------------------------------------------
# discover_runs + load_runs
# ---------------------------------------------------------------------------


def _write_report(dir_: Path, name: str, report: dict) -> Path:
    path = dir_ / name
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_discover_runs_returns_sorted_jsons(tmp_path: Path) -> None:
    _write_report(tmp_path, "z-2026-05-10T01-gemma4_e4b.json", _make_report())
    _write_report(tmp_path, "a-2026-05-10T00-gemma4_e4b.json", _make_report())
    paths = discover_runs(tmp_path)
    assert [p.name for p in paths] == [
        "a-2026-05-10T00-gemma4_e4b.json",
        "z-2026-05-10T01-gemma4_e4b.json",
    ]


def test_discover_runs_skips_aggregate_files(tmp_path: Path) -> None:
    _write_report(tmp_path, "scorer-output.json", _make_report())
    _write_report(tmp_path, f"{AGGREGATE_PREFIX}previous.json", _make_report())
    paths = discover_runs(tmp_path)
    assert [p.name for p in paths] == ["scorer-output.json"]


def test_discover_runs_filters_by_model(tmp_path: Path) -> None:
    _write_report(tmp_path, "small.json", _make_report(model="gemma4:e4b"))
    _write_report(tmp_path, "big.json", _make_report(model="gemma4:26b"))
    paths = discover_runs(tmp_path, model="gemma4:e4b")
    assert [p.name for p in paths] == ["small.json"]


def test_discover_runs_missing_dir_returns_empty(tmp_path: Path) -> None:
    assert discover_runs(tmp_path / "nope") == []


def test_load_runs_rejects_mixed_models(tmp_path: Path) -> None:
    p1 = _write_report(tmp_path, "a.json", _make_report(model="gemma4:e4b"))
    p2 = _write_report(tmp_path, "b.json", _make_report(model="gemma4:26b"))
    with pytest.raises(ValueError, match="mixed models"):
        load_runs([p1, p2])


def test_load_runs_rejects_mixed_prompt_versions(tmp_path: Path) -> None:
    p1 = _write_report(tmp_path, "a.json", _make_report(prompt_version="2"))
    p2 = _write_report(tmp_path, "b.json", _make_report(prompt_version="3"))
    with pytest.raises(ValueError, match="mixed prompt versions"):
        load_runs([p1, p2])


def test_load_runs_allow_mixed_overrides_consistency(tmp_path: Path) -> None:
    p1 = _write_report(tmp_path, "a.json", _make_report(model="gemma4:e4b"))
    p2 = _write_report(tmp_path, "b.json", _make_report(model="gemma4:26b"))
    reports, common = load_runs([p1, p2], allow_mixed=True)
    assert len(reports) == 2
    assert common["model"] == ["gemma4:26b", "gemma4:e4b"]


def test_load_runs_empty_raises() -> None:
    with pytest.raises(ValueError):
        load_runs([])


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def test_markdown_renders_mean_plus_std(tmp_path: Path) -> None:
    reports = [
        _make_report(overall=_cell(0.90, 0.90, 0.90, support=25)),
        _make_report(overall=_cell(0.94, 0.94, 0.94, support=25)),
    ]
    metrics = aggregate_metrics(reports)
    report = build_aggregate_report(
        reports=reports,
        paths=[tmp_path / "a.json", tmp_path / "b.json"],
        metrics=metrics,
        common={"model": "gemma4:e4b", "prompt_version": "3", "n_runs": 2},
        aggregated_at="2026-05-10T15:00:00+00:00",
    )
    md_path = tmp_path / "out.md"
    write_markdown_aggregate(report, md_path)
    md = md_path.read_text(encoding="utf-8")
    # Mean=0.92, sample std with N=2 = 0.04/sqrt(2) ≈ 0.0283.
    assert "0.920 ± 0.028" in md
    assert "**Model:** `gemma4:e4b`" in md
    assert "**Prompt version:** v3" in md
    assert "N = 2 runs" in md


def test_markdown_renders_point_estimate_for_n1(tmp_path: Path) -> None:
    reports = [_make_report(overall=_cell(0.91, 0.91, 0.91, support=25))]
    metrics = aggregate_metrics(reports)
    report = build_aggregate_report(
        reports=reports,
        paths=[tmp_path / "a.json"],
        metrics=metrics,
        common={"model": "gemma4:e4b", "prompt_version": "3", "n_runs": 1},
        aggregated_at="2026-05-10T15:00:00+00:00",
    )
    md_path = tmp_path / "out.md"
    write_markdown_aggregate(report, md_path)
    md = md_path.read_text(encoding="utf-8")
    # Cells in n=1 mode are point estimates — no "mean ± std" suffix.
    assert "0.910 ±" not in md
    assert "0.910" in md


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------


def test_main_writes_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    for i in range(3):
        _write_report(
            runs,
            f"r{i}.json",
            _make_report(overall=_cell(0.90 + i * 0.02, 0.90, 0.90, support=25)),
        )

    out = tmp_path / "agg.json"
    md = tmp_path / "agg.md"
    main(
        [
            "--runs-dir",
            str(runs),
            "--out",
            str(out),
            "--markdown-out",
            str(md),
        ]
    )

    assert out.exists()
    assert md.exists()
    decoded = json.loads(out.read_text(encoding="utf-8"))
    assert decoded["common"]["n_runs"] == 3
    assert decoded["metrics"]["overall"]["precision"]["n"] == 3
    assert decoded["metrics"]["overall"]["precision"]["mean"] == pytest.approx(0.92)

    captured = capsys.readouterr()
    assert "aggregating 3 run(s)" in captured.out
    assert "P=0.920" in captured.out


def test_main_exits_when_no_runs(tmp_path: Path) -> None:
    empty = tmp_path / "runs"
    empty.mkdir()
    with pytest.raises(SystemExit):
        main(["--runs-dir", str(empty)])


def test_main_paths_overrides_discovery(tmp_path: Path) -> None:
    p1 = _write_report(tmp_path, "a.json", _make_report())
    p2 = _write_report(tmp_path, "b.json", _make_report())
    out = tmp_path / "agg.json"
    md = tmp_path / "agg.md"
    main(
        [
            "--paths",
            f"{p1},{p2}",
            "--out",
            str(out),
            "--markdown-out",
            str(md),
        ]
    )
    decoded = json.loads(out.read_text(encoding="utf-8"))
    assert decoded["common"]["n_runs"] == 2
