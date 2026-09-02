# planner-bench

Benchmark LLM-serving autoscaling forecasters on GPU-hours and SLO violations, not
forecast error.

## What this measures

NVIDIA Dynamo's SLA Planner autoscales prefill and decode workers for LLM serving. It
picks worker counts from a one-step point forecast of the next adjustment interval,
through a load predictor interface with one abstract method:

```python
def predict_next(self) -> float
```

One scalar, one interval ahead, no uncertainty. Dynamo ships this as
`load_predictor = "arima"` in `components/src/dynamo/planner/config/defaults.py`
(`SLAPlannerDefaults`), so ARIMA, not `constant`, is the incumbent this benchmark treats
as the thing a new predictor has to beat.

Forecasting benchmarks report MAE or CRPS on curated datasets. That is not the number an
infrastructure engineer needs. This benchmark asks instead: given this trace, does
swapping the forecaster change GPU-hours and SLO violations, and by how much. A forecaster
that is measurably worse on MAE but never under-provisions during a burst is the better
forecaster for this decision, and MAE alone would not show that.

## The three hypotheses

Each is falsifiable and each is reported whether it holds or not, per workload, never
pooled across workloads.

- **H1**: A time-series foundation model (TSFM) predictor beats `constant`, `arima`,
  `kalman` and `prophet` on GPU-hours at equal SLO violation rate, under Dynamo's current
  one-step point interface.
- **H2**: Provisioning against a forecast quantile (P90) beats provisioning against any
  point estimate, on GPU-hours at equal SLO violation rate. This is the headline
  hypothesis: if it holds, the finding is not "our model is better," it is
  "`predict_next() -> float` is the bottleneck," and the concrete follow-up is an issue on
  `ai-dynamo/dynamo` proposing an optional `predict_quantiles()` on `BasePredictor`, opened
  only if H2 holds.
- **H3**: Jointly forecasting (request rate, ISL, OSL) as a multivariate series beats
  three independent univariate predictors.

Two reference predictors bound the whole benchmark: `oracle` (perfect foresight of the
next interval, the upper bound on what any forecaster can achieve) and `constant` (last
observed value, the do-nothing baseline). The gap between them is the total headroom
available to forecasting on a given workload. If that gap is small, H1 through H3 are all
uninteresting on that workload regardless of which predictor wins, and that is itself a
result worth reporting.

**RESULTS: not filled in by this task. Placeholders below, one table per workload, to be
replaced from the run in `results/hypotheses.json` (produced by
`scripts_run_hypotheses.py` against `data/cache/BurstGPT_without_fails_1.csv`).**

### Oracle versus constant (headroom)

`<PLACEHOLDER: oracle GPU-hours vs constant GPU-hours at the same target violation rate,
per workload>`

### H1: TSFM versus the classical predictors

`<PLACEHOLDER: one table per workload, columns predictor / GPU-hours / SLO violation rate
/ headroom, sorted by GPU-hours, for constant, arima, kalman, prophet, timesfm, chronos,
oracle>`

### H2: quantile provisioning versus point provisioning

`<PLACEHOLDER: point policy GPU-hours vs quantile policy GPU-hours at matched violation
rate, per predictor per workload>`

### H3: multivariate versus univariate forecasting

`<PLACEHOLDER: timesfm_multivariate vs timesfm_univariate GPU-hours and violation rate,
per workload>`

## How to run it

```bash
pip install -e .[classical]           # arima, kalman, prophet
# optional, separately licensed extras:
pip install -e .[timesfm]             # non-commercial, non-production weights, see Licensing
pip install -e .[chronos]             # Apache-2.0 weights

mkdir -p data/cache
curl -L -o data/cache/BurstGPT_1.csv \
  https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv
# see docs/CALIBRATION.md, question 4, for why the without-fails variant is
# used for the headline results if you want that file instead

uv run planner-bench --workload data/cache/BurstGPT_1.csv \
  --predictors constant arima oracle
```

This writes `scoreboard.json` and `scoreboard.md` and prints the markdown table. The
`--max-intervals` flag bounds how much of the trace is scored (a full BurstGPT trace is
roughly 29,000 intervals at Dynamo's 180 second cadence, not runnable end to end on a
laptop); `--policy point|quantile` and `--quantile-level` select the H2 treatment;
`--list-predictors` prints the available predictor names.

## How it works

Four stages, each testable alone:

```
traces/      raw trace           -> binned (t, request_rate, isl, osl)
predictors/  history             -> forecast (point or quantiles)
policy/      forecast            -> (n_prefill, n_decode)
sim/         capacity + actuals  -> achieved TTFT, ITL, GPU-seconds
```

`traces/` normalizes a raw trace (currently BurstGPT) to intervals at Dynamo's adjustment
cadence. `predictors/` wraps the same libraries Dynamo uses (`pmdarima`, `filterpy`,
`prophet`) behind `BasePredictor`, vendored verbatim from Dynamo, plus `timesfm`, `chronos`
and the `oracle`/`constant` reference predictors. `policy/` turns a forecast into worker
counts using Dynamo's SLA formula. `sim/` is an analytic capacity model that scores what
those worker counts actually achieve against the interval's real arrivals.

The invariant the whole benchmark depends on: **predictors see only history, the simulator
always sees ground truth.** A predictor's `predict_next()` call at interval *i* is fed
data only through interval *i - 1*; the simulator that scores the resulting provisioning
decision is then run against interval *i*'s true request rate, ISL and OSL. That separation
is what makes this a decision benchmark rather than a forecasting benchmark: a predictor
cannot get credit for provisioning correctly by having secretly seen the future.

Every predictor is first tuned to the same target SLO violation rate via a headroom sweep,
then compared on GPU-hours at that matched rate. Comparing GPU-hours at unmatched SLO
rates is meaningless and is the most likely way to misread this benchmark's output.

## Known limitations

Written now, not added later under review pressure.

- **The simulator is analytic, not an engine simulator.** It is a closed-form capacity
  model (M/M/1 prefill queueing, a fixed-point decode batch solve), not a trace-driven
  simulation of a real serving engine's scheduler. Only relative comparisons under the
  same engine profile are meaningful; no absolute GPU-hours number here should be read as
  what a real deployment would spend.
- **Violation is decided per interval and weighted by requests, not per request.** An
  interval's TTFT and ITL are computed from aggregate per-interval quantities (mean ISL,
  mean OSL, interval request rate), not simulated per individual request, and the reported
  violation rate weights each interval's verdict by its request count rather than scoring
  each request independently.
- **ITL saturates rather than growing without bound under severe decode overload.** The
  achieved ITL is capped at `iter_time(max_batch_size)`: once the implied resident batch
  exceeds the engine's concurrency limit, the model treats the excess as queueing rather
  than as unboundedly inflating per-token latency, and the TTFT model only covers prefill
  queueing, not decode queueing. This means severe decode overload is under-penalised in
  magnitude relative to what a real engine would show, though the interval is still
  correctly marked as a violation either way.
- **The engine profile is not calibrated against a public source.** `DEFAULT_ENGINE` in
  `planner_bench/cli.py` uses placeholder numbers (`prefill_tokens_per_s=20000`,
  `decode_iter_s_at_batch1=0.010`, `batch_slowdown_alpha=0.02`, `max_batch_size=256`).
  Neither vLLM's published performance posts nor Dynamo's own profiler outputs were found
  to expose prefill throughput, decode iteration time at batch 1, and a batch-slowdown
  coefficient for one model on one GPU as quotable numbers rather than image-only charts.
  See `docs/CALIBRATION.md`, question 1, for the sources checked. An uncalibrated engine
  profile with this caveat stated is defensible; the same numbers presented as calibrated
  would not be.
- **Worker spin-up lead time is assumed to be zero.** It is not present in Dynamo's
  `planner/config/defaults.py`, and no fixed value was found in Dynamo's docs or
  Kubernetes deployment configuration either (see `docs/CALIBRATION.md`, question 2). This
  assumption favours every predictor equally, since none of them is asked to plan around a
  lag the harness does not model, but it specifically understates the value of multi-step
  forecasting: real lead time is the reason a one-step point forecast is structurally
  insufficient, since a decision made from interval *i*'s forecast cannot come online until
  *i + lead time*. Assuming zero lead time hides exactly that gap.
- **The SageServe cross-check was not run.** `shashwatj07/SageServe`'s simulator can, in
  principle, be driven independently of its own scheduler: its `Arbiter` is an abstract
  base class and its own examples already select between multiple concrete arbiters by
  config. A real cross-check is therefore feasible but was not attempted here, both because
  the machine this was written on was mid-run on this benchmark's own results and because
  the integration work (a request-level trace adapter, a custom arbiter replaying this
  benchmark's provisioning plan, and reconciling two different engine performance models)
  is substantial. See `docs/CALIBRATION.md`, question 3, for what it would concretely
  involve.
- **The evaluated window is a bounded slice of a much longer trace.** A full BurstGPT
  trace is roughly 29,000 intervals at Dynamo's 180 second cadence, which is not runnable
  end to end on a laptop. Every scoreboard states the size of the slice it evaluated
  against the trace's true length; results above this line should be read against that
  stated window, not assumed to hold over the full trace.
- **Our ARIMA is not Dynamo's ARIMA.** Ours refits `pmdarima.auto_arima` from scratch on
  every call; Dynamo's upstream implementation fits once and updates incrementally, and has
  a `log1p` fallback path ours does not. An audit comparing the two measured ours as
  stronger, not weaker: RMSE 0.277 versus 2.355 on a busy window, and 0.168 versus 0.334 on
  a sparse one. So the incumbent this benchmark compares against is not strawmanned by
  being a weaker reimplementation, but it is also not literally Dynamo's implementation,
  and any claim about "Dynamo's ARIMA" specifically should be read with that in mind.
- **On this trace, our ARIMA frequently selects order (0, 1, 0)**, a pure random walk
  whose one-step prediction is just the last observed value. "Beats ARIMA" and "beats
  last-value" may therefore be close to the same claim on this workload, and the headline
  numbers above should not be over-read as a win against a sophisticated time-series model
  specifically, when much of the time the fitted model reduces to `constant`.
- **Only one trace family is implemented.** The design spec lists a second trace loader
  for SageServe's own traces; it is not implemented. `traces/burstgpt.py` is the only
  loader, and a SageServe loader would slot in beside it with no changes to any other
  module once that trace format is read and understood.

## Licensing

Code in this repository is MIT (see `LICENSE`). `planner_bench/predictors/vendored_base.py`
is copied verbatim from NVIDIA Dynamo (Apache-2.0), with attribution preserved in the file
header; see `docs/UPSTREAM.md` for the pinned upstream commit. BurstGPT
(`HPMLL/BurstGPT`) is CC-BY-4.0. TimesFM 3.0 weights are released under a non-commercial,
non-production license, which is why `chronos` (Apache-2.0 weights) is included as a
commercially usable answer to the same question.
