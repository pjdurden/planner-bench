"""Aggregate per-interval results into the numbers the benchmark reports.

GPU-hours and SLO violation rate are the headline pair, reported separately and
never combined into a single score. They trade off against each other, and
collapsing them would hide the entire point of the benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from planner_bench.types import IntervalResult

# An interval counts as over-provisioned when it met both SLAs with more than
# this multiple of the workers actually needed to meet them.
_OVER_PROVISION_FACTOR = 2.0


@dataclass(frozen=True)
class RunMetrics:
    gpu_hours: float
    slo_violation_rate: float
    intervals_under: int
    intervals_over: int
    n_intervals: int
    total_requests: float
    forecast_mae: float

    def to_dict(self) -> dict:
        return asdict(self)


def mae(forecast: list[float], actual: list[float]) -> float:
    """Mean absolute error. Reported for contrast, never used for ranking."""
    if len(forecast) != len(actual):
        raise ValueError("forecast and actual must be the same length")
    if not forecast:
        return 0.0
    return sum(abs(f - a) for f, a in zip(forecast, actual)) / len(forecast)


def summarise(
    results: list[IntervalResult],
    forecast_rates: list[float],
    actual_rates: list[float],
) -> RunMetrics:
    if not results:
        raise ValueError("cannot summarise an empty run")

    gpu_seconds = sum(r.gpu_seconds for r in results)
    total_requests = sum(r.requests for r in results)
    violated_requests = sum(r.requests for r in results if r.violated)

    met = [r for r in results if not r.violated]
    median_workers = (
        sorted(r.provision.total_workers for r in met)[len(met) // 2] if met else 0
    )
    intervals_over = sum(
        1
        for r in met
        if median_workers > 0
        and r.provision.total_workers > _OVER_PROVISION_FACTOR * median_workers
    )

    return RunMetrics(
        gpu_hours=gpu_seconds / 3600.0,
        slo_violation_rate=(violated_requests / total_requests) if total_requests else 0.0,
        intervals_under=sum(1 for r in results if r.violated),
        intervals_over=intervals_over,
        n_intervals=len(results),
        total_requests=total_requests,
        forecast_mae=mae(forecast_rates, actual_rates),
    )
