import json
from pathlib import Path

import pytest
from planner_bench import runner
from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.report import build_scoreboard, render_markdown
from planner_bench.traces.synthetic import step_burst

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)
GOLDEN = Path("tests/golden/scoreboard_synthetic.json")


def _board():
    return build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["constant", "oracle"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
    )


def test_scoreboard_has_an_entry_per_predictor():
    board = _board()
    assert set(board["results"]) == {"constant", "oracle"}


def test_scoreboard_records_the_workload_name():
    assert _board()["workload"] == "synthetic-step-burst"


def test_scoreboard_is_deterministic():
    assert _board() == _board()


def test_scoreboard_matches_the_golden_file():
    if not GOLDEN.exists():
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(_board(), indent=2, sort_keys=True))
        pytest.skip("golden file created; re-run to compare")
    assert _board() == json.loads(GOLDEN.read_text())


def test_markdown_mentions_every_predictor_and_has_no_em_dashes():
    md = render_markdown(_board())
    assert "constant" in md and "oracle" in md
    assert "—" not in md


# --- Task 12: the scoreboard records which policy produced each row ---


def test_scoreboard_records_the_policy_used():
    assert _board()["policy"] == "point"


def test_scoreboard_records_the_quantile_policy_when_selected():
    board = build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["constant"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
        policy="quantile", quantile_level=0.9,
    )
    assert board["policy"] == "quantile"


def test_markdown_states_which_policy_produced_the_board():
    md = render_markdown(_board())
    assert "Policy: point" in md


# --- Directed addition 1: predictor fallback counts reach the scoreboard ---


def test_fallback_count_is_zero_on_a_healthy_arima_run():
    pytest.importorskip("pmdarima")
    board = build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["arima"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
    )
    assert board["results"]["arima"]["fallback_count"] == 0


def test_fallback_count_is_nonzero_when_the_fit_always_raises_and_reaches_the_scoreboard(monkeypatch):
    pytest.importorskip("pmdarima")
    import pmdarima

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(pmdarima, "auto_arima", boom)

    board = build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["arima"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
    )
    assert board["results"]["arima"]["fallback_count"] > 0

    md = render_markdown(board)
    assert "fallback" in md.lower()


def test_fallback_count_is_zero_for_predictors_without_fallback_tracking():
    board = _board()
    assert board["results"]["constant"]["fallback_count"] == 0
    assert board["results"]["oracle"]["fallback_count"] == 0


def test_building_a_scoreboard_row_forecasts_exactly_once_per_predictor(monkeypatch):
    """Regression guard: reading fallback_count off a row must not add a second forecast pass.

    build_scoreboard gets the fallback total from sweep_headroom_with_counts,
    which calls forecast_series_with_counts exactly once per predictor before
    its grid loop (see runner.sweep_headroom_with_counts). A version that
    instead replayed each predictor separately to read fallback_count back
    out, as an earlier draft of this module did, would call the forecasting
    function twice per predictor and double the dominant cost of a run at
    BurstGPT scale. This counts calls to forecast_series_with_counts, since
    that is what sweep_headroom_with_counts actually calls.
    """
    calls = []
    real = runner.forecast_series_with_counts

    def counting(series, predictor, warmup, policy="point", quantile_level=0.9):
        calls.append(predictor)
        return real(series, predictor, warmup, policy, quantile_level)

    monkeypatch.setattr(runner, "forecast_series_with_counts", counting)
    build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["constant", "oracle"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
    )
    assert calls == ["constant", "oracle"]


# --- Directed addition 2: intervals_infeasible cannot be hidden behind gpu_hours ---


def _fake_board(rows: dict[str, int]) -> dict:
    """Build a minimal scoreboard-shaped dict, one row per (name, intervals_infeasible).

    Every row is given matched_target=True so these fixtures stay isolated to
    the intervals_infeasible warning: the target-match warning tested below
    has its own fixture.
    """
    return {
        "workload": "fake",
        "policy": "point",
        "interval_s": 180.0,
        "n_intervals_total": 40,
        "n_intervals_scored": 40,
        "max_intervals": 2000,
        "target_violation_rate": 0.01,
        "sla": {"ttft_s": 0.5, "itl_s": 0.05},
        "results": {
            name: {
                "headroom": 1.0,
                "fallback_count": 0,
                "matched_target": True,
                "gpu_hours": 1.0 + i,
                "slo_violation_rate": 0.0,
                "intervals_under": 0,
                "intervals_over": 0,
                "n_intervals": 35,
                "total_requests": 100.0,
                "forecast_mae": 0.1,
                "intervals_infeasible": infeasible,
            }
            for i, (name, infeasible) in enumerate(rows.items())
        },
    }


def test_no_warning_when_intervals_infeasible_is_uniform_across_rows():
    board = _fake_board({"constant": 0, "oracle": 0})
    md = render_markdown(board)
    assert "not comparable" not in md.lower()


def test_warning_when_intervals_infeasible_differs_across_rows():
    board = _fake_board({"constant": 3, "oracle": 0})
    md = render_markdown(board)
    assert "not comparable" in md.lower()
    assert "gpu-hours" in md.lower()


def test_intervals_infeasible_is_a_scoreboard_field_and_rendered_next_to_gpu_hours():
    board = _board()
    for r in board["results"].values():
        assert "intervals_infeasible" in r
    md = render_markdown(board)
    header = [line for line in md.splitlines() if line.startswith("| predictor")][0]
    cols = [c.strip() for c in header.split("|")]
    gpu_idx = cols.index("GPU-hours")
    assert cols[gpu_idx + 1] == "intervals infeasible"


# --- Directed addition 3: bound the evaluated window ---


def test_max_intervals_bounds_the_scored_window():
    board = build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["constant"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
        max_intervals=10,
    )
    assert board["n_intervals_scored"] == 10
    assert board["n_intervals_total"] == 40


def test_max_intervals_default_has_no_effect_on_the_synthetic_trace():
    board = _board()
    assert board["max_intervals"] == 2000
    assert board["n_intervals_scored"] == board["n_intervals_total"] == 40


# --- Fix round: the header must not assert a match that did not happen ---


def _matched_board(matched: dict[str, bool]) -> dict:
    """Minimal scoreboard dict, one row per (name, matched_target).

    intervals_infeasible is uniform across rows so that warning stays quiet;
    these tests are isolated to the target-match warning.
    """
    return {
        "workload": "fake",
        "policy": "point",
        "interval_s": 180.0,
        "n_intervals_total": 40,
        "n_intervals_scored": 40,
        "max_intervals": 2000,
        "target_violation_rate": 0.01,
        "sla": {"ttft_s": 0.5, "itl_s": 0.05},
        "results": {
            name: {
                "headroom": 1.0,
                "fallback_count": 0,
                "matched_target": is_matched,
                "gpu_hours": 1.0 + i,
                "slo_violation_rate": 0.0 if is_matched else 0.5,
                "intervals_under": 0,
                "intervals_over": 0,
                "n_intervals": 35,
                "total_requests": 100.0,
                "forecast_mae": 0.1,
                "intervals_infeasible": 0,
            }
            for i, (name, is_matched) in enumerate(matched.items())
        },
    }


def test_no_warning_when_every_row_matched_the_target():
    board = _matched_board({"constant": True, "oracle": True})
    md = render_markdown(board)
    assert "did not reach the target" not in md


def test_warning_names_the_predictor_that_missed_the_target():
    board = _matched_board({"constant": False, "oracle": True})
    md = render_markdown(board)
    warn_lines = [line for line in md.splitlines() if "did not reach the target" in line]
    assert len(warn_lines) == 1
    assert "`constant`" in warn_lines[0]
    assert "`oracle`" not in warn_lines[0]


def test_no_warning_from_a_real_run_where_the_grid_reaches_every_target():
    """A target loose enough for both predictors to hit it renders no warning."""
    board = build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["constant", "oracle"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=1.0, grid=[1.0],
    )
    assert all(r["matched_target"] for r in board["results"].values())
    md = render_markdown(board)
    assert "did not reach the target" not in md


def test_header_does_not_claim_a_match_occurred():
    """Regression: the header used to word the target as an accomplished fact."""
    md = render_markdown(_board())
    assert "Matched" not in md
    assert "Target violation rate" in md


def test_matched_target_is_false_only_when_the_achieved_rate_exceeds_the_target():
    """constant's grid never reaches 1% on this trace (see test_runner.py's
    test_sweep_headroom_finds_the_cheapest_setting_meeting_the_target, which
    needs headroom past 8.0 on the same workload); oracle never violates."""
    board = _board()
    assert board["results"]["constant"]["slo_violation_rate"] > board["target_violation_rate"]
    assert board["results"]["constant"]["matched_target"] is False
    assert board["results"]["oracle"]["slo_violation_rate"] <= board["target_violation_rate"]
    assert board["results"]["oracle"]["matched_target"] is True


def test_markdown_has_no_em_dashes_when_the_target_miss_warning_fires():
    """_board() has a mismatched row (constant), so this exercises the new
    warning text specifically, not just the header and table."""
    md = render_markdown(_board())
    assert "did not reach the target" in md
    assert "—" not in md
