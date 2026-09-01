import pytest
from planner_bench.score import RunMetrics, mae, summarise
from planner_bench.types import IntervalResult, Provision


def _result(idx, *, workers=2, violated=False, requests=100.0, interval_s=180.0):
    return IntervalResult(
        index=idx,
        provision=Provision(workers, workers),
        achieved_ttft_s=1.0 if violated else 0.1,
        achieved_itl_s=0.01,
        ttft_violated=violated,
        itl_violated=False,
        requests=requests,
        gpu_seconds=2 * workers * interval_s,
    )


def test_gpu_hours_sums_gpu_seconds_and_converts():
    m = summarise([_result(0), _result(1)], [1.0, 1.0], [1.0, 1.0])
    assert m.gpu_hours == pytest.approx((2 * 2 * 180.0 * 2) / 3600.0)


def test_slo_violation_rate_is_request_weighted():
    results = [
        _result(0, violated=True, requests=300.0),
        _result(1, violated=False, requests=100.0),
    ]
    m = summarise(results, [1.0, 1.0], [1.0, 1.0])
    assert m.slo_violation_rate == pytest.approx(0.75)


def test_zero_requests_gives_zero_violation_rate_not_a_division_error():
    m = summarise([_result(0, requests=0.0)], [0.0], [0.0])
    assert m.slo_violation_rate == 0.0


def test_intervals_under_counts_violations():
    results = [_result(0, violated=True), _result(1), _result(2, violated=True)]
    m = summarise(results, [1.0] * 3, [1.0] * 3)
    assert m.intervals_under == 2


def test_mae_is_the_mean_absolute_error():
    assert mae([1.0, 2.0, 3.0], [1.0, 4.0, 3.0]) == pytest.approx(2.0 / 3.0)


def test_mae_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        mae([1.0], [1.0, 2.0])


def test_summarise_rejects_empty_results():
    with pytest.raises(ValueError):
        summarise([], [], [])
