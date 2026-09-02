"""Build and render the scoreboard.

Every predictor is first tuned to the same SLO violation rate via a headroom
sweep, then compared on GPU-hours. Comparing cost at unmatched SLO would be
meaningless, so the matched violation rate is reported alongside every row.

GPU-hours and SLO violation rate are never combined into a single score: they
trade off against each other and collapsing them would hide the point of the
benchmark. There is also no dollar figure anywhere in this module. GPU-hours
is a count of resource time, not a cost claim.
"""

from __future__ import annotations

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.runner import RunConfig, sweep_headroom_with_counts
from planner_bench.types import IntervalSeries

# A full BurstGPT trace is roughly 29,000 intervals at Dynamo's 180 second
# cadence, which is not runnable on a laptop. This bounds the window scored
# by default; --max-intervals in the CLI overrides it.
DEFAULT_MAX_INTERVALS = 2000

# Floating point tolerance for deciding whether a row's achieved violation
# rate counts as having met the target, so an equal-in-practice rate that is
# a hair above the target from rounding is not flagged as a miss.
_TARGET_MATCH_TOLERANCE = 1e-9


def _bounded(series: IntervalSeries, max_intervals: int) -> IntervalSeries:
    """Cap a series to its first ``max_intervals`` intervals.

    Truncation lives here deliberately, not in the trace loader. A loader's
    job is to represent a trace faithfully, however long it is; deciding how
    much of it gets scored is a reporting-layer decision, and keeping it here
    is what lets the scoreboard report the evaluated window against the
    trace's true length rather than silently redefining that length. It has
    no effect on the synthetic trace used in tests, which is only 40
    intervals.
    """
    if len(series) <= max_intervals:
        return series
    return IntervalSeries(
        name=series.name,
        interval_s=series.interval_s,
        request_rate=series.request_rate[:max_intervals],
        isl=series.isl[:max_intervals],
        osl=series.osl[:max_intervals],
    )


def build_scoreboard(
    series: IntervalSeries,
    predictors: list[str],
    engine: EngineProfile,
    targets: SlaTargets,
    target_violation_rate: float,
    grid: list[float],
    max_intervals: int = DEFAULT_MAX_INTERVALS,
    policy: str = "point",
    quantile_level: float = 0.9,
) -> dict:
    scored = _bounded(series, max_intervals)

    results = {}
    for name in predictors:
        headroom, metrics, fallback_count = sweep_headroom_with_counts(
            scored,
            RunConfig(
                predictor=name, engine=engine, targets=targets,
                policy=policy, quantile_level=quantile_level,
            ),
            target_violation_rate=target_violation_rate,
            grid=grid,
        )
        # The headroom sweep returns the largest grid point's metrics when no
        # point on the grid reaches the target, rather than raising: see
        # sweep_headroom's docstring. That means a row's own achieved
        # violation rate can be worse than the target the header states, and
        # GPU-hours is then not a fair comparison for that row. Recording
        # whether the sweep actually matched lets a reader (or a consumer of
        # the json) tell without re-deriving it from the two rates.
        matched_target = (
            metrics.slo_violation_rate <= target_violation_rate + _TARGET_MATCH_TOLERANCE
        )
        results[name] = {
            "headroom": headroom,
            "fallback_count": fallback_count,
            "matched_target": matched_target,
            **metrics.to_dict(),
        }

    return {
        "workload": series.name,
        "policy": policy,
        "interval_s": series.interval_s,
        "n_intervals_total": len(series),
        "n_intervals_scored": len(scored),
        "max_intervals": max_intervals,
        "target_violation_rate": target_violation_rate,
        "sla": {"ttft_s": targets.ttft_s, "itl_s": targets.itl_s},
        "results": results,
    }


def render_markdown(scoreboard: dict) -> str:
    """Render one workload's scoreboard. No em dashes, no absolute cost claims."""
    rows = sorted(
        scoreboard["results"].items(), key=lambda kv: kv[1]["gpu_hours"]
    )
    lines = [
        f"## {scoreboard['workload']}",
        "",
        f"Policy: {scoreboard['policy']}.",
        "",
        f"SLA: TTFT {scoreboard['sla']['ttft_s']}s, ITL {scoreboard['sla']['itl_s']}s. "
        f"Target violation rate: {scoreboard['target_violation_rate']:.1%}.",
        "",
        f"Evaluated {scoreboard['n_intervals_scored']} of "
        f"{scoreboard['n_intervals_total']} intervals in this trace "
        f"(max {scoreboard['max_intervals']}).",
        "",
    ]

    infeasible_values = {r["intervals_infeasible"] for r in scoreboard["results"].values()}
    if len(infeasible_values) > 1:
        lines += [
            "Warning: intervals infeasible differs across the rows below, so "
            "GPU-hours is not comparable across them. An interval whose "
            "forecast made the SLA unmeetable at any worker count is always "
            "billed at the minimum worker count and can never register as "
            "over-provisioned, so a predictor that forecasts more such "
            "intervals can come out cheaper for a reason that has nothing to "
            "do with forecast quality.",
            "",
        ]

    missed = sorted(
        name for name, r in scoreboard["results"].items() if not r["matched_target"]
    )
    if missed:
        names = ", ".join(f"`{name}`" for name in missed)
        lines += [
            f"Warning: {names} did not reach the target violation rate on this "
            "grid; the headroom sweep returned its largest point's metrics "
            "instead of a point that met the target. GPU-hours is not "
            "comparable for those rows against rows that did reach the "
            "target, since they were never tuned to the same violation rate "
            "in the first place.",
            "",
        ]

    lines += [
        "| predictor | GPU-hours | intervals infeasible | violation rate | "
        "headroom | intervals under | forecast MAE | fallback count |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        lines.append(
            f"| `{name}` | {r['gpu_hours']:.2f} | {r['intervals_infeasible']} | "
            f"{r['slo_violation_rate']:.2%} | {r['headroom']:.2f} | "
            f"{r['intervals_under']} | {r['forecast_mae']:.3f} | "
            f"{r['fallback_count']} |"
        )
    lines += [
        "",
        "Lower GPU-hours is better, at equal violation rate and equal intervals "
        "infeasible. Forecast MAE and fallback count are shown for contrast and "
        "are not ranking metrics.",
    ]
    return "\n".join(lines)
