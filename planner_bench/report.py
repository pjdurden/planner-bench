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
from planner_bench.predictors import get_predictor
from planner_bench.runner import RunConfig, sweep_headroom
from planner_bench.types import IntervalSeries

# A full BurstGPT trace is roughly 29,000 intervals at Dynamo's 180 second
# cadence, which is not runnable on a laptop. This bounds the window scored
# by default; --max-intervals in the CLI overrides it.
DEFAULT_MAX_INTERVALS = 2000


def _bounded(series: IntervalSeries, max_intervals: int) -> IntervalSeries:
    """Cap a series to its first ``max_intervals`` intervals.

    A later task moves the truncation into the trace loader itself, so a full
    BurstGPT csv is never read past what will be scored. Applying the bound
    here as well means the scoreboard's reported window is always accurate
    regardless of where a series came from, and it already has real effect on
    a large trace even before that loader-level change lands. It has no
    effect on the synthetic trace used in tests, which is only 40 intervals.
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


def _predictor_fallback_count(series: IntervalSeries, predictor: str) -> int:
    """Total fallback occurrences a predictor incurs forecasting this series.

    ARIMA, Kalman and Prophet each count how many times their fit raised and
    they silently returned the last observed value instead (see
    ``planner_bench.predictors.classical``). ARIMA is Dynamo's shipped
    default, so a version skew that makes it fail on every call would
    otherwise degrade it to last-value prediction with nothing in the
    published output revealing why; any predictor beating a silently
    degraded ARIMA baseline would look better for a bogus reason.

    ``planner_bench.runner.forecast_series`` constructs its predictor
    instances internally and discards them once it has their forecasts, so
    the count is not reachable through it without changing a return type
    that other already-committed tests pin to a plain list. This replays the
    same feed loop (a predictor is fed interval i-1 before being asked to
    forecast interval i) against fresh, disposable instances used only to
    read ``fallback_count`` back out afterwards. Everything here is
    deterministic, so the count matches what the real forecast pass saw.
    Predictors without a ``fallback_count`` attribute, such as constant and
    oracle, contribute zero.
    """
    total = 0
    for channel in (series.request_rate, series.isl, series.osl):
        pred = get_predictor(predictor)()
        for i in range(1, len(series)):
            pred.add_data_point(channel[i - 1])
            pred.predict_next()
        total += getattr(pred, "fallback_count", 0)
    return total


def build_scoreboard(
    series: IntervalSeries,
    predictors: list[str],
    engine: EngineProfile,
    targets: SlaTargets,
    target_violation_rate: float,
    grid: list[float],
    max_intervals: int = DEFAULT_MAX_INTERVALS,
) -> dict:
    scored = _bounded(series, max_intervals)

    results = {}
    for name in predictors:
        headroom, metrics = sweep_headroom(
            scored,
            RunConfig(predictor=name, engine=engine, targets=targets),
            target_violation_rate=target_violation_rate,
            grid=grid,
        )
        results[name] = {
            "headroom": headroom,
            "fallback_count": _predictor_fallback_count(scored, name),
            **metrics.to_dict(),
        }

    return {
        "workload": series.name,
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
        f"SLA: TTFT {scoreboard['sla']['ttft_s']}s, ITL {scoreboard['sla']['itl_s']}s. "
        f"Matched at a violation rate of {scoreboard['target_violation_rate']:.1%}.",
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
