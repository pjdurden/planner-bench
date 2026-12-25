"""Re-rank the published window under other engine profiles and targets.

Replays saved forecasts (results/forecasts_w4550_n400_x20.json), so no model is
run. arima is absent: its forecasts were too slow to regenerate.

    python scripts_profile_sensitivity.py    # writes results/profile_sensitivity.json
"""
import json
from pathlib import Path

from planner_bench.engine import EngineProfile
from planner_bench.runner import RunConfig, evaluate
from planner_bench.traces.burstgpt import load_burstgpt
from planner_bench.types import Forecast
from scripts_sensitivity import ENGINE, TARGETS, TRACE, WARMUP, trailing, window

START = 4550
GRID = [round(1.0 + 0.05 * i, 2) for i in range(381)]
CASES = {
    "published": (ENGINE, 0.01),
    "prefill 10k tok/s": (EngineProfile(10000.0, 0.010, 0.02, 256), 0.01),
    "prefill 40k tok/s": (EngineProfile(40000.0, 0.010, 0.02, 256), 0.01),
    "decode iteration 20 ms": (EngineProfile(20000.0, 0.020, 0.02, 256), 0.01),
    "batch slowdown 0.05": (EngineProfile(20000.0, 0.010, 0.05, 256), 0.01),
    "target 0.5%": (ENGINE, 0.005),
    "target 2%": (ENGINE, 0.02),
    "target 5%": (ENGINE, 0.05),
}


def load_forecasts(series) -> dict:
    saved = json.loads(Path("results/forecasts_w4550_n400_x20.json").read_text())
    rows = {"mean3": (trailing(series, 3, lambda v: sum(v) / len(v)), "point")}
    for name, d in saved["predictors"].items():
        p90 = d.get("rate_p90") or [None] * len(series)
        # Same guard as the runner: a zero sequence length falls back to interval 0's.
        fc = [Forecast(rate=r, isl=i if i > 0 else series.isl[0],
                       osl=o if o > 0 else series.osl[0],
                       rate_quantiles=None if q is None else {0.9: q})
              for r, i, o, q in zip(d["rate"], d["isl"], d["osl"], p90)]
        rows[name] = (fc, "point")
        if "rate_p90" in d:
            rows[f"{name} P90"] = (fc, "quantile")
    return rows


def main() -> None:
    series = window(load_burstgpt(TRACE, interval_s=180.0), START)
    forecasts = load_forecasts(series)
    out = {}
    for case, (engine, target) in CASES.items():
        out[case] = {}
        for name, (fc, policy) in forecasts.items():
            for h in GRID:
                m = evaluate(series, fc, RunConfig(
                    predictor="constant", engine=engine, targets=TARGETS, headroom=h,
                    warmup=WARMUP, policy=policy))
                if m.slo_violation_rate <= target:
                    break
            out[case][name] = {"gpu_hours": round(m.gpu_hours, 2), "headroom": h,
                               "violation_rate": round(m.slo_violation_rate, 4),
                               "matched_target": m.slo_violation_rate <= target}
        ranked = sorted((v["gpu_hours"], k) for k, v in out[case].items() if v["matched_target"])
        print(f"{case}: " + ", ".join(f"{k} {g:.1f}" for g, k in ranked), flush=True)
    Path("results/profile_sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
