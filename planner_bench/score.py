"""Aggregate per-interval results into the numbers the benchmark reports.

GPU-hours and SLO violation rate are the headline pair, reported separately and
never combined into a single score. They trade off against each other, and
collapsing them would hide the entire point of the benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from planner_bench.types import IntervalResult

# An interval counts as over-provisioned when it met both SLAs with more than
# this multiple of the workers the same policy would have chosen if it had
# known that interval's actual load.
_OVER_PROVISION_FACTOR = 2.0


@dataclass(frozen=True)
class RunMetrics:
    gpu_hours: float
    slo_violation_rate: float
    intervals_under: int
    intervals_over: int | None
    n_intervals: int
    total_requests: float
    forecast_mae: float
    # Scored intervals whose forecast sequence length breached the SLA on its
    # own, so that no worker count could have met it. Kept separate from
    # intervals_under: such an interval is a property of the engine profile and
    # the workload, not a forecasting mistake, and folding it into
    # intervals_under would blame a predictor for something it could not fix.
    intervals_infeasible: int = 0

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
    required_workers: list[int] | None = None,
    intervals_infeasible: int = 0,
) -> RunMetrics:
    if not results:
        raise ValueError("cannot summarise an empty run")

    if required_workers is not None and len(required_workers) != len(results):
        raise ValueError("required_workers and results must be the same length")

    gpu_seconds = sum(r.gpu_seconds for r in results)
    total_requests = sum(r.requests for r in results)
    violated_requests = sum(r.requests for r in results if r.violated)

    if required_workers is None:
        intervals_over = None
    else:
        intervals_over = sum(
            1
            for r, needed in zip(results, required_workers)
            if not r.violated
            and r.provision.total_workers > _OVER_PROVISION_FACTOR * needed
        )

    return RunMetrics(
        gpu_hours=gpu_seconds / 3600.0,
        slo_violation_rate=(violated_requests / total_requests) if total_requests else 0.0,
        intervals_under=sum(1 for r in results if r.violated),
        intervals_over=intervals_over,
        n_intervals=len(results),
        total_requests=total_requests,
        forecast_mae=mae(forecast_rates, actual_rates),
        intervals_infeasible=intervals_infeasible,
    )
