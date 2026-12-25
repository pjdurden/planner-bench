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

## Results

Run: trace `BurstGPT_without_fails_1.csv`, intervals `[4550:4950]`, 400 of the trace's
29,278 intervals. Target violation rate 1.0%, SLA TTFT 0.5s / ITL 0.05s, warmup 5
intervals, headroom grid `[1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 9.0, 12.0]`. Every predictor
below is swept to the cheapest headroom on that grid that meets the target before
GPU-hours are compared; comparing GPU-hours at unmatched violation rates is meaningless.
Produced by `scripts_run_hypotheses.py`, results in `results/hypotheses.json`.

Request rate is scaled 20x for every table below. At its true rate this slice of
BurstGPT sits far below what one engine can serve under the placeholder engine profile
(see Known limitations): at 1x, 0 of the 400 intervals need more than one prefill
engine, so every predictor's forecast maps to the same provisioning decision and the
benchmark cannot discriminate between predictors at all. At 20x, 247 of 400 do.
BurstGPT's own README endorses scaling RPS to match an evaluation setup; the scaling is
applied identically to every predictor and is an experiment configuration, not a change
to anything under test.

Reproduce every table below with:

```bash
python scripts_run_hypotheses.py 400 4550 20
```

The three arguments are `MAX_INTERVALS START RATE_SCALE`: 400 intervals, starting at
offset 4550 in the trace, request rate scaled 20x. This writes
`results/hypotheses.json`.

### Bracketing: oracle versus constant

| predictor | GPU-hours | violation rate | matched target | headroom |
|---|---|---|---|---|
| `oracle` | 73.85 | 0.00% | yes | 1.00 |
| `constant` | 175.00 | 0.49% | yes | 3.00 |

Perfect foresight is roughly 50 to 58% cheaper than last-value at the same target (the
headroom grid is coarse enough, see Known limitations, that the exact figure depends on
where in the grid each row's true minimum headroom falls; 58% is the upper end, read off
the reported grid points directly), so there is real and large headroom for forecasting
on this workload. That framing matters for H1 through H3 below: a negative result there
means these forecasters did not capture the available headroom, not that there was
nothing to capture.

At equal headroom, `oracle` and `constant` cost identical GPU-hours on this window at
every grid point tested (verified directly: 73.85, 85.60, 96.30, 122.65, 175.00, 278.80,
482.70 and 636.30 at headroom 1.00 through 12.00, for both predictors, exactly). This is
because `constant`'s provisioning is a one-interval shift of `oracle`'s: it predicts
interval *i* with interval *i-1*'s true value, so at a shared headroom the two policies
size every interval identically except for how quickly they react to a change, which
headroom (not forecast accuracy) absorbs. The entire oracle-versus-`constant` gap above
therefore flows through the headroom the sweep selects, not through per-interval sizing.
Needing no safety margin is precisely the value of foresight.

### H1: a TSFM versus the classical predictors

| predictor | GPU-hours | violation rate | matched target | headroom |
|---|---|---|---|---|
| `oracle` | 73.85 | 0.00% | yes | 1.00 |
| `constant` | 175.00 | 0.49% | yes | 3.00 |
| `timesfm` | 176.85 | 0.49% | yes | 3.00 |
| `chronos` | 264.05 | 0.27% | yes | 5.00 |
| `kalman` | 370.30 | 0.93% | yes | 5.00 |
| `arima` (see below) | 501.95 | 0.24% | yes | 9.00 |
| `prophet` | 1253.95 | 2.35% | **no** | 12.00 |

**H1 does not hold on this window.** The cheapest predictor meeting the target on this
grid is `constant`, plain last-value. `timesfm` is within roughly 1% of it, which on a single 400-interval window
with no repetition (and on the same coarse headroom grid as the bracketing figures
above) is a tie at this resolution, not a win for either. `prophet` never reached the
target anywhere on the grid, so its GPU-hours are not comparable to the rows above it;
it is included for completeness, not as a competitive result.

**The `arima` row did not reproduce.** A full re-run on another machine, with the locked
library versions, met the target at headroom 3.00 with 180.30 GPU-hours, not at 9.00 with
501.95. That is level with `constant`, so the earlier claim that Dynamo's default costs 2 to 3x
last-value is withdrawn. At a 0.05 grid step the re-run costs 140.15, the cheapest non-oracle
row. The request-rate forecasts match the published run (MAE 11.3003 in both), so the
difference is in the sequence-length forecasts. `auto_arima` is numerically unstable on those:
scaling the history by random factors within 1e-9 of 1 moved the ISL or OSL forecast by more
than 1% in 6 of the 40 busiest intervals, in one case from 8.0 to 23.2 tokens. Which intervals
differed in the published run is unknown, because its forecasts were not saved. Treat any single
`arima` figure here as one draw.

`arima` does cost far more to run: 2382.5 seconds of forecasting in the published run, against
0.0 for `constant`.

### H2: quantile versus point provisioning

Only `timesfm` and `chronos` express quantiles; every other predictor degrades to the
point policy by design, which is the fair comparison here rather than an exclusion.

| predictor | point GPU-hours | point violation | quantile GPU-hours | quantile violation |
|---|---|---|---|---|
| `timesfm` | 176.85 | 0.49% | 221.80 | 0.28% |
| `chronos` | 264.05 | 0.27% | 179.25 | 0.99% |

**H2 does not hold cleanly.** Quantile provisioning helped `chronos` (roughly 30%
cheaper) and hurt `timesfm` (roughly 25% dearer). The `chronos` pair sits two rows
apart on the same coarse headroom grid discussed above, so read that figure as "helped
substantially," not as a precise multiplier. The `timesfm` pair landed on the same
headroom row in both runs (3.00 in both), so its gap isn't a grid-resolution artifact;
the residual uncertainty there is only that both rows are upper bounds of their own true
minima. One predictor helped and one hurt is not evidence for the interface change the
hypothesis proposes.

### H3: multivariate versus univariate forecasting

| configuration | GPU-hours | violation rate |
|---|---|---|
| `timesfm` multivariate | 176.15 | 0.49% |
| `timesfm` univariate | 176.85 | 0.49% |

**H3 is not supported here.** A 0.4% difference on one window with no repetition is noise,
not evidence that joint forecasting helps or hurts. The gap depends on the headroom grid: see
"A finer grid, other windows and other engine profiles" below.

### A finer grid, other windows and other engine profiles

Three checks on the tables above. `arima` here is the re-run, not the published run.

**Grid step.** The same window and forecasts, with headroom stepped by 0.05:

| predictor | policy | GPU-hours, published grid | GPU-hours, 0.05 step | headroom | violating intervals |
|---|---|---|---|---|---|
| `oracle` | point | 73.85 | 73.85 | 1.00 | 0 |
| `arima` (re-run) | point | 180.30 | 140.15 | 2.25 | 3 |
| `chronos` | quantile | 179.25 | 142.70 | 1.55 | 2 |
| `timesfm` multivariate | point | 176.15 | 144.55 | 2.40 | 3 |
| mean of last 3 | point | not run | 147.10 | 2.40 | 4 |
| `constant` | point | 175.00 | 160.30 | 2.70 | 4 |
| `timesfm` | point | 176.85 | 161.60 | 2.70 | 3 |
| `timesfm` | quantile | 221.80 | 186.65 | 2.45 | 2 |
| `chronos` | point | 264.05 | 224.50 | 4.20 | 4 |
| `kalman` | point | 370.30 | 300.15 | 4.00 | 8 |

On the published grid `constant` is the cheapest non-oracle row. At the finer step three model
rows pass it: `arima` by 13%, `chronos` with quantiles by 11% and multivariate `timesfm` by 10%. The 0.4% gap
in the H3 table becomes 11% (144.55 against 161.60). So "ties" in the tables above partly
reflect rows landing on the same grid point. All three are only 2 to 5% below a three-interval
mean, on one window and 2 to 4 violating intervals, so this is not evidence for H1, H2 or H3
either. H2 still splits by model (`chronos` helped, `timesfm` hurt).

**Window.** `python scripts_sensitivity.py` repeats the 0.05 sweep for the free predictors on
15 windows (`results/sensitivity.json`). In 5 of them `constant` already equals the oracle, so
no forecaster can win. In the other 10, `constant` is cheapest in 5, the maximum of the last
three intervals in 3, and their mean in 2. "Last-value is the cheapest" is a result about the
published window and grid, not about the trace.

`chronos` was also run on two of those windows, and `constant` was cheaper than both of its
policies there: 123.0 against 142.3 (point) and 138.2 (P90) at start 10000, and 211.8 against
308.1 (P90) at start 16000, where the point policy missed the target up to headroom 20.95. Its
lead on the published window does not carry over to them.

**Engine profile and target.** `python scripts_profile_sensitivity.py` replays the saved
forecasts for the published window under other placeholder engine numbers and other violation
targets, again at a 0.05 step (`results/profile_sensitivity.json`):

| change | cheapest | then | `constant` ranks |
|---|---|---|---|
| none | `arima` 140.2 | `chronos` P90 142.7 | 5th |
| prefill 10k tokens/s | `timesfm` P90 306.4 | `constant` 341.4 | 2nd |
| prefill 40k tokens/s | `timesfm` P90 90.8 | `chronos` P90 106.8 | 6th |
| decode iteration 20 ms | `timesfm` P90 323.2 | mean of last 3 434.1 | 5th |
| batch slowdown 0.05 | `timesfm` P90 310.2 | mean of last 3 443.3 | 6th |
| target 0.5% | `arima` 140.2 | `timesfm` multivariate 144.6 | 4th |
| target 2% | `timesfm` multivariate 92.3 | `timesfm` P90 93.2 | 3rd |
| target 5% | `timesfm` 81.8 | `constant` 81.9 | 2nd |

`timesfm` with quantiles is seventh of nine under the published profile and first under all four
other profiles. `arima` goes from first to second last when decode is slower. The H2 result therefore depends on engine numbers that this repository does not
claim are calibrated. Calibrating the profile matters more than adding predictors. `kalman`
is in the last two places in every case.

### The trace's quiet opening window

The same run against the trace's quiet opening window (intervals 0 to 400, unscaled)
produced identical numbers for all seven predictors: every interval landed at the
provisioning floor, because request load there sits far below what one engine can
serve. That is a real property of this workload, not a benchmark artifact, and is
recorded in `results/hypotheses_lowload_window0.json`.

## How to run it

```bash
pip install -e .[classical]           # arima, kalman, prophet
# optional, separately licensed extras:
pip install -e .[timesfm]             # non-commercial, non-production weights, see Licensing
pip install -e .[chronos]             # Apache-2.0 weights

mkdir -p data/cache
curl -L -o data/cache/BurstGPT_without_fails_1.csv \
  https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_without_fails_1.csv
# the headline results in ## Results above are from this without-fails variant, not
# BurstGPT_1.csv; see docs/CALIBRATION.md, question 4, for why

uv run planner-bench --workload data/cache/BurstGPT_without_fails_1.csv \
  --predictors constant arima oracle
```

This writes `scoreboard.json` and `scoreboard.md` and prints the markdown table. The
`--max-intervals` flag bounds how much of the trace is scored (a full BurstGPT trace is
roughly 29,000 intervals at Dynamo's 180 second cadence, not runnable end to end on a
laptop); `--policy point|quantile` and `--quantile-level` select the H2 treatment;
`--list-predictors` prints the available predictor names. The CLI has no window offset
or rate-scaling flag, so this invocation only scores the trace's quiet opening region at
its true rate and will not discriminate between predictors (see "The trace's quiet
opening window" below); it demonstrates the CLI, not the headline numbers. For the
published numbers, use the reproducing command in `## Results` above.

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
  same engine profile are meaningful, and the ranking itself changes with the profile (see
  "A finer grid, other windows and other engine profiles"); no absolute GPU-hours number here should be read as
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
- **The headline results are a single window with no repetition.** They come from one
  400-interval slice run once per predictor, not a distribution over multiple windows or
  seeds. Differences of a few percent (`timesfm` versus `constant` in H1, multivariate
  versus univariate in H3) are not resolvable at this sample size and should be read as
  ties, not as an ordering of predictors in general.
- **Headroom is swept on a coarse grid.** The grid `[1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 9.0,
  12.0]` has adjacent ratios up to 1.8x. Every non-oracle row above is reported at the
  cheapest grid point that meets the target, which is an upper bound on the cost at that
  row's true minimum feasible headroom, not the true minimum itself. Every reported ratio
  between two swept rows is therefore a rough figure. A 0.05 step changes the
  ordering: `arima` (re-run), `chronos` with quantiles and multivariate `timesfm` become
  cheaper than `constant`. See "A finer grid,
  other windows and other engine profiles" above.
- **The violation target rests on a handful of intervals.** Of 395 scored intervals, the
  matched rows violate in 2 to 8. The busiest interval alone holds 0.9% of all requests, so
  a single miss there nearly uses up the 1% target.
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
