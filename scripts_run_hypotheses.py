"""Produce the H1, H2 and H3 results on real BurstGPT data.

Forecasts are computed ONCE per predictor with the quantile policy active, then
replayed under both policies. The point policy ignores rate_quantiles, so both
hypotheses share one forecasting pass, which is the dominant cost.
"""
import json, sys, time
from pathlib import Path

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.runner import (
    RunConfig, evaluate, forecast_multivariate_with_counts, forecast_series_with_counts,
)
from planner_bench.traces.burstgpt import load_burstgpt

TRACE = Path("data/cache/BurstGPT_without_fails_1.csv")
MAX_INTERVALS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0
RATE_SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
WARMUP = 5
# README's ## Results table is produced by exactly this (MAX_INTERVALS, START,
# RATE_SCALE) triple: `python scripts_run_hypotheses.py 400 4550 20`. A bare run
# (all three arguments defaulted) lands on the trace's quiet opening window
# instead, which is degenerate -- see "The trace's quiet opening window" in the
# README. Every run gets its own output file named after its own arguments, so
# a bare or exploratory run can never clobber the published results/hypotheses.json;
# that file is only (re)written when the arguments match the published config.
OUT_PATH = Path(f"results/hypotheses_w{START}_n{MAX_INTERVALS}_x{RATE_SCALE:g}.json")
PUBLISHED_ARGS = (400, 4550, 20.0)
IS_PUBLISHED_RUN = (MAX_INTERVALS, START, RATE_SCALE) == PUBLISHED_ARGS
TARGET = 0.01
GRID = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 9.0, 12.0]
ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)
PREDICTORS = ["constant", "arima", "kalman", "prophet", "timesfm", "chronos", "oracle"]


def bounded(series, n, start=0):
    """A contiguous slice. The slice is chosen deliberately and is reported."""
    from planner_bench.types import IntervalSeries
    lo, hi = start, start + n
    # BurstGPT's absolute rate reflects one regional Azure deployment and sits far
    # below a single engine's capacity under this engine profile, so every forecast
    # maps to the same provisioning decision. The dataset's own README endorses
    # scaling RPS to match an evaluation setup. The factor is reported.
    return IntervalSeries(
        name=f"{series.name}[{lo}:{hi}]x{RATE_SCALE:g}", interval_s=series.interval_s,
        request_rate=[v * RATE_SCALE for v in series.request_rate[lo:hi]],
        isl=series.isl[lo:hi], osl=series.osl[lo:hi],
    )


def sweep(series, forecasts, name, policy):
    """Cheapest headroom meeting the target, else the largest grid point."""
    last = None
    for h in sorted(GRID):
        cfg = RunConfig(predictor=name, engine=ENGINE, targets=TARGETS, headroom=h,
                        warmup=WARMUP, policy=policy, quantile_level=0.9)
        m = evaluate(series, forecasts, cfg)
        last = (h, m)
        if m.slo_violation_rate <= TARGET:
            return h, m, True
    return last[0], last[1], False


def row(h, m, matched, fallbacks, secs):
    return {"headroom": h, "matched_target": matched, "fallback_count": fallbacks,
            "forecast_seconds": round(secs, 1), **m.to_dict()}


def write_outputs(out):
    """Write this run's own output file, and refresh results/hypotheses.json
    only when the arguments match the published configuration (400 4550 20).
    A bare or exploratory run must never overwrite the headline results.
    """
    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True))
    if IS_PUBLISHED_RUN:
        Path("results/hypotheses.json").write_text(json.dumps(out, indent=2, sort_keys=True))


full = load_burstgpt(TRACE, interval_s=180.0)
series = bounded(full, MAX_INTERVALS, START)
out = {"trace": TRACE.name, "n_intervals_total": len(full), "n_intervals_evaluated": len(series), "window_start": START, "rate_scale": RATE_SCALE,
       "interval_s": 180.0, "warmup": WARMUP, "target_violation_rate": TARGET, "grid": GRID,
       "sla": {"ttft_s": TARGETS.ttft_s, "itl_s": TARGETS.itl_s}, "H1": {}, "H2": {}, "H3": {}}
print(f"trace {TRACE.name}: {len(full)} intervals total, evaluating {len(series)}", flush=True)

for name in PREDICTORS:
    t0 = time.time()
    forecasts, fb = forecast_series_with_counts(series, name, WARMUP, policy="quantile",
                                                quantile_level=0.9)
    secs = time.time() - t0
    has_q = any(f.rate_quantiles for f in forecasts)
    for hyp, policy in (("H1", "point"), ("H2", "quantile")):
        h, m, matched = sweep(series, forecasts, name, policy)
        out[hyp][name] = row(h, m, matched, fb, secs)
    print(f"  {name:9s} forecast {secs:7.1f}s  quantiles={has_q}  "
          f"H1 gpu={out['H1'][name]['gpu_hours']:.2f} viol={out['H1'][name]['slo_violation_rate']:.4f}  "
          f"H2 gpu={out['H2'][name]['gpu_hours']:.2f} viol={out['H2'][name]['slo_violation_rate']:.4f}",
          flush=True)
    write_outputs(out)

t0 = time.time()
mv_forecasts, mv_fb = forecast_multivariate_with_counts(series, WARMUP)
secs = time.time() - t0
h, m, matched = sweep(series, mv_forecasts, "timesfm", "point")
out["H3"]["timesfm_multivariate"] = row(h, m, matched, mv_fb, secs)
out["H3"]["timesfm_univariate"] = out["H1"]["timesfm"]
print(f"  {'mv-timesfm':9s} forecast {secs:7.1f}s  "
      f"H3 gpu={m.gpu_hours:.2f} viol={m.slo_violation_rate:.4f}", flush=True)

write_outputs(out)
print(f"wrote {OUT_PATH}" + (" and results/hypotheses.json (published config)"
                              if IS_PUBLISHED_RUN else ""), flush=True)
