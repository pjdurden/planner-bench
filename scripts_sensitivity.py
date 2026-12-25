"""How far the headline table moves with the grid step and the window.

Uses only predictors that cost nothing to run, so it finishes in minutes:
constant, the mean and max of the last three intervals, and the oracle.

    python scripts_sensitivity.py            # writes results/sensitivity.json

Every window is 400 intervals with request rate scaled 20x, as in
scripts_run_hypotheses.py. Headroom is stepped by 0.05 up to 20.
"""
import json
from pathlib import Path

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.runner import RunConfig, evaluate
from planner_bench.traces.burstgpt import load_burstgpt
from planner_bench.types import Forecast, IntervalSeries

TRACE = Path("data/cache/BurstGPT_without_fails_1.csv")
STARTS = [4550, 1000, 3000, 6000, 8000, 10000, 12000, 14000, 16000, 18000,
          20000, 22000, 24000, 26000, 28000]
N, SCALE, WARMUP, TARGET = 400, 20.0, 5, 0.01
STEP = 0.05
GRID = [round(1.0 + STEP * i, 2) for i in range(381)]
ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)


def window(full: IntervalSeries, start: int) -> IntervalSeries:
    stop = start + N
    return IntervalSeries(
        name=f"{full.name}[{start}:{stop}]x{SCALE:g}", interval_s=full.interval_s,
        request_rate=[v * SCALE for v in full.request_rate[start:stop]],
        isl=full.isl[start:stop], osl=full.osl[start:stop],
    )


def trailing(series: IntervalSeries, k: int, reduce) -> list[Forecast]:
    """Forecast interval i from the k intervals before it. Interval 0 is unscored."""
    out = []
    for i in range(len(series)):
        past = series.request_rate[max(0, i - k):i] or series.request_rate[:1]
        j = max(0, i - 1)
        out.append(Forecast(rate=reduce(past), isl=series.isl[j], osl=series.osl[j]))
    return out


def oracle(series: IntervalSeries) -> list[Forecast]:
    return [Forecast(rate=r, isl=i, osl=o)
            for r, i, o in zip(series.request_rate, series.isl, series.osl)]


def cheapest(series: IntervalSeries, forecasts: list[Forecast]) -> dict:
    for h in GRID:
        m = evaluate(series, forecasts, RunConfig(
            predictor="constant", engine=ENGINE, targets=TARGETS, headroom=h, warmup=WARMUP))
        if m.slo_violation_rate <= TARGET:
            break
    return {"headroom": h, "gpu_hours": round(m.gpu_hours, 2),
            "violation_rate": round(m.slo_violation_rate, 4),
            "violating_intervals": m.intervals_under,
            "matched_target": m.slo_violation_rate <= TARGET}


def main() -> None:
    full = load_burstgpt(TRACE, interval_s=180.0)
    rows = {}
    for start in STARTS:
        s = window(full, start)
        rows[start] = {
            "oracle": cheapest(s, oracle(s)),
            "constant": cheapest(s, trailing(s, 1, max)),
            "mean3": cheapest(s, trailing(s, 3, lambda v: sum(v) / len(v))),
            "max3": cheapest(s, trailing(s, 3, max)),
        }
        print(start, "  ".join(f"{k} {v['gpu_hours']:.1f} (h={v['headroom']:.2f})"
                               for k, v in rows[start].items()), flush=True)
    out = {"n_intervals": N, "rate_scale": SCALE, "target": TARGET, "step": STEP,
           "windows": rows}
    Path("results/sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
