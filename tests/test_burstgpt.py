from pathlib import Path

import pytest
from planner_bench.traces.burstgpt import load_burstgpt

FIXTURE = Path("tests/fixtures/burstgpt_sample.csv")
LEADING_EMPTY_FIXTURE = Path("tests/fixtures/burstgpt_leading_empty.csv")


def test_bins_cover_the_whole_trace_including_empty_intervals():
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert len(ts) == 4          # t=10..700 spans four 180s bins


def test_request_rate_is_count_over_interval_length():
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert ts.request_rate[0] == pytest.approx(3 / 180.0)
    assert ts.request_rate[1] == pytest.approx(1 / 180.0)
    assert ts.request_rate[2] == 0.0


def test_isl_and_osl_are_interval_means():
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert ts.isl[0] == pytest.approx((100 + 300 + 200) / 3)
    assert ts.osl[0] == pytest.approx((50 + 150 + 100) / 3)


def test_empty_intervals_carry_the_last_seen_sequence_lengths():
    """A zero-traffic interval has no mean, so the previous one is carried forward
    rather than producing a zero that would make the policy provision nonsense."""
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert ts.isl[2] == ts.isl[1]
    assert ts.osl[2] == ts.osl[1]


def test_leading_empty_intervals_report_zero_not_a_future_bins_values():
    """Regression: bins before the first request must not be backfilled from
    whichever later bin happens to have data. That would leak a future value
    into what a predictor's history is supposed to treat as past-only."""
    ts = load_burstgpt(LEADING_EMPTY_FIXTURE, interval_s=180.0)
    assert ts.request_rate[0] == 0.0 and ts.request_rate[1] == 0.0
    assert ts.isl[0] == 0.0 and ts.osl[0] == 0.0
    assert ts.isl[1] == 0.0 and ts.osl[1] == 0.0


def test_carry_forward_still_works_after_the_first_populated_bin():
    ts = load_burstgpt(LEADING_EMPTY_FIXTURE, interval_s=180.0)
    assert ts.isl[2] == pytest.approx(200.0)
    assert ts.osl[2] == pytest.approx(100.0)
    # bin 3 is empty and comes after bin 2, which had data, so it must carry
    # bin 2's values forward rather than reporting zero.
    assert ts.isl[3] == ts.isl[2]
    assert ts.osl[3] == ts.osl[2]
    assert ts.isl[4] == pytest.approx(500.0)
    assert ts.osl[4] == pytest.approx(300.0)


def test_filtering_by_model_selects_a_distinct_workload():
    ts = load_burstgpt(FIXTURE, interval_s=180.0, model="GPT-4")
    assert ts.isl[0] == pytest.approx(200.0)
    assert "GPT-4" in ts.name


def test_filtering_by_log_type_selects_a_distinct_workload():
    ts = load_burstgpt(FIXTURE, interval_s=180.0, log_type="API log")
    assert ts.request_rate[0] == pytest.approx(1 / 180.0)


def test_filtering_everything_out_raises_rather_than_returning_empty():
    with pytest.raises(ValueError, match="no rows"):
        load_burstgpt(FIXTURE, interval_s=180.0, model="Nonexistent")


def test_missing_file_raises_with_a_download_hint():
    with pytest.raises(FileNotFoundError, match="HPMLL/BurstGPT"):
        load_burstgpt(Path("/nonexistent/BurstGPT_1.csv"))
