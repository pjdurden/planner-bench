"""Deterministic synthetic traces used as test fixtures.

A step burst is piecewise constant, so the optimal provisioning for every
interval can be derived by hand. That makes it the one trace where the
simulator can be asserted against a closed-form answer rather than a golden file.
"""

from __future__ import annotations

from planner_bench.types import IntervalSeries


def step_burst(
    n_intervals: int = 40,
    base_rate: float = 2.0,
    burst_rate: float = 20.0,
    burst_start: int = 20,
    burst_len: int = 5,
    isl: float = 2000.0,
    osl: float = 200.0,
    interval_s: float = 180.0,
) -> IntervalSeries:
    """A flat load with one rectangular burst. No randomness."""
    rate = [
        burst_rate if burst_start <= i < burst_start + burst_len else base_rate
        for i in range(n_intervals)
    ]
    return IntervalSeries(
        name="synthetic-step-burst",
        interval_s=interval_s,
        request_rate=rate,
        isl=[isl] * n_intervals,
        osl=[osl] * n_intervals,
    )
