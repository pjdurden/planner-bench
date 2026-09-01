# planner-bench: design

Date: 2026-09-01
Status: approved, not yet implemented

## Problem

NVIDIA Dynamo's SLA Planner autoscales prefill and decode workers for LLM serving. It
picks worker counts from a forecast of the next adjustment interval, and it ships four
load predictors: `constant`, `ARIMA`, `Kalman`, `Prophet`
(`components/src/dynamo/planner/core/load/predictors.py`, Apache-2.0).

The abstract method every predictor implements is:

```python
def predict_next(self) -> float
```

One scalar. One interval ahead. No uncertainty. The planner instantiates three
independent predictors, one each for request rate, input sequence length (ISL) and
output sequence length (OSL).

Three things about that are worth measuring and nobody has published measurements:

1. Whether a zero-shot time-series foundation model (TSFM) does better than the
   classical predictors on real serving traces.
2. Whether a point estimate is the right thing to ask for at all, given that the cost of
   under-provisioning (SLO violations) and over-provisioning (wasted GPU-hours) are not
   symmetric.
3. Whether forecasting request rate, ISL and OSL independently leaves accuracy on the
   table, given that they are correlated.

The wider literature (SageServe, SIGMETRICS 2026; PRISM) builds bespoke forecasters and
reports end-to-end system wins. The forecasting literature (GIFT-Eval, FEV-Bench, TIME)
reports MAE and CRPS on curated datasets. Neither reports the number an infrastructure
engineer needs: given this trace, does swapping the forecaster change GPU-hours and SLO
violations, and by how much.

MAE is the wrong metric for this decision. A forecast that is 10% worse on MAE but never
under-provisions during a burst is the better forecast. That gap between forecast error
and decision quality is what this benchmark measures.

## Hypotheses

Each is falsifiable and each is reported whether it holds or not.

- **H1**: A TSFM predictor beats `constant`, `ARIMA`, `Kalman` and `Prophet` on GPU-hours
  at equal SLO violation rate, under Dynamo's current one-step point interface.
- **H2**: Provisioning against a forecast quantile (P90) beats provisioning against any
  point estimate, on GPU-hours at equal SLO violation rate.
- **H3**: Jointly forecasting (request rate, ISL, OSL) as a multivariate series beats
  three independent univariate predictors.

H2 is the headline. If it holds, the finding is not "our model is better", it is
"`predict_next() -> float` is the bottleneck", and the concrete upstream proposal is an
optional `predict_quantiles()` on `BasePredictor`.

## Bracketing result

Two reference predictors bound the whole benchmark:

- `oracle`: perfect foresight of the next interval. Upper bound on what any forecaster
  can achieve.
- `constant`: last observed value. The do-nothing baseline.

`arima` is Dynamo's shipped default (`load_predictor = "arima"`), so ARIMA, not
`constant`, is the incumbent that a new predictor has to beat to justify a change.

The gap between `oracle` and `constant` is the total headroom available to forecasting. If `oracle` beats
`constant` by only a few percent on GPU-hours, then no forecaster matters on this
workload, H1 through H3 are all uninteresting, and that is the repository's headline
finding. This is deliberate: the project has a publishable result independent of whether
TimesFM wins.

## Architecture

Five units. Each has one purpose, a defined interface, and is testable alone.

```
traces/      raw trace           -> binned (t, request_rate, isl, osl)
predictors/  history             -> forecast (point or quantiles)
policy/      forecast            -> (n_prefill, n_decode)
sim/         capacity + actuals  -> achieved TTFT, ITL, GPU-seconds
score/       per-interval results-> scoreboard
```

### traces/

Loaders normalize a raw trace to a dataframe binned at the adjustment interval, with
columns `t`, `request_rate`, `isl`, `osl`.

- BurstGPT (CC-BY-4.0, `HPMLL/BurstGPT`). 5.29M requests over 121 days for set 1, plus a
  110-day set 3. Schema is `Timestamp` (seconds from day 0), `Session ID`, `Elapsed
  time`, `Model`, `Request tokens`, `Response tokens`, `Total tokens`, `Log Type`.
  `Request tokens` maps to ISL, `Response tokens` to OSL, binned `Timestamp` counts to
  request rate. `BurstGPT_1.csv` (50MB) is committed in that repo; the rest are release
  assets.
- SageServe traces (MIT, `shashwatj07/SageServe`), added second.

Traces are downloaded on demand into a gitignored cache, never vendored. A small
synthetic trace with a known burst is committed as a test fixture.

Splitting `Model` (GPT-3.5 vs GPT-4) and `Log Type` (conversation vs API) yields several
distinct workload shapes from one dataset. Results are reported per workload, not
pooled, because burstiness differs sharply between them and a pooled average would hide
exactly the behaviour under test.

### predictors/

`BasePredictor` is vendored verbatim from Dynamo (Apache-2.0, attribution preserved in
the file header) so that any predictor written here is drop-in for the real planner. The
vendored copy is pinned to a recorded upstream commit; a test asserts our copy still
matches upstream so drift is caught rather than discovered later.

Implementations: `constant`, `arima`, `kalman`, `prophet` (thin wrappers over the same
libraries Dynamo uses: `pmdarima`, `filterpy`, `prophet`), `timesfm`, `chronos`,
`oracle`.

For H2 the base class is extended with an optional method, which is exactly the upstream
proposal being tested:

```python
def predict_quantiles(self, levels: list[float]) -> dict[float, float]:
    """Optional. Predictors that cannot express uncertainty do not implement it."""
```

For H3 a multivariate predictor forecasts all three targets in one call. This does not
fit `BasePredictor`, which is itself part of the finding, so it lives behind a separate
`MultivariatePredictor` interface and the H3 comparison is reported separately from H1.

TimesFM weights are non-commercial and non-production. `timesfm` is therefore an optional
extra (`pip install planner-bench[timesfm]`), the license restriction is stated in the
README, and `chronos` (Apache-2.0 weights) is included so there is a
commercially-usable answer to the same question.

### policy/

Converts a forecast to worker counts using Dynamo's SLA formula: given predicted rate,
ISL and OSL, and TTFT and ITL targets, compute prefill and decode worker counts from a
profiled per-worker throughput table.

Two variants:

- `point`: current Dynamo behaviour, provision for the point estimate.
- `quantile`: provision for the P90 (level configurable), the H2 treatment.

Defaults are taken from Dynamo's `planner/config/defaults.py`:
`throughput_adjustment_interval_seconds = 180` (so one forecast step is 3 minutes),
`ttft_ms = 500.0`, `itl_ms = 50.0`, `prophet_window_size = 50`.

Worker spin-up lead time is a separate policy parameter. Lead time is what makes a
one-step forecast structurally insufficient, so it is explicit and configurable rather
than assumed to be zero. Its default still has to be sourced from Dynamo's deployment
behaviour rather than guessed.

### sim/

An analytic serving model. Input is a worker count and the interval's actual arrivals.
Output is achieved TTFT, ITL, queue depth and GPU-seconds consumed.

The simulator always sees ground truth. Predictors only ever see history. That separation
is what makes this a decision benchmark rather than a forecasting benchmark.

### score/

Per configuration, reported separately and never combined into one number:

- GPU-hours consumed
- SLO violation rate (fraction of requests missing TTFT or ITL)
- intervals under-provisioned, intervals over-provisioned
- for context only, and explicitly not the headline: forecast MAE

The primary comparison is GPU-hours at matched SLO violation rate, obtained by sweeping
each predictor's provisioning headroom to equalize SLO before comparing cost. Comparing
cost at unmatched SLO is meaningless and is the most likely way to get this wrong.

Output is `scoreboard.md` and `scoreboard.json`.

## Fidelity, and what is done about it

Simulator fidelity is the main threat to the result and the most likely reason for a
reviewer to dismiss it. Three mitigations, all stated in the README rather than buried:

1. The analytic model is calibrated against published TTFT and ITL curves, and the
   calibration procedure and its source are documented.
2. Only relative results are claimed. "TimesFM used 8% fewer GPU-hours than ARIMA at
   equal SLO" survives a fidelity error that "TimesFM saves $2.5M/month" does not. No
   absolute dollar figures anywhere in the repository.
3. A subset of configurations is cross-checked against SageServe's released simulator and
   the delta is published. If the ranking holds across two independently written
   simulators, the ranking is probably real. If it does not, that is reported too.

A "known limitations" section is part of the README from the first commit, not added
later under review pressure.

## Testing

Test-driven throughout.

- Synthetic trace with an analytically derivable optimum: a step-function burst where the
  oracle's correct provisioning can be computed in closed form. The simulator is asserted
  against that answer.
- Every predictor is tested against the `BasePredictor` contract, including the
  `minimum_data_points` cold start and the leading-zero idle-skip behaviour that Dynamo's
  base class implements in `add_data_point`.
- A test asserts the vendored `BasePredictor` still matches the pinned upstream file.
- Determinism: fixed seeds, and a test that two runs of the same configuration produce
  byte-identical scoreboards.
- Golden-file tests on `scoreboard.json`.
- `oracle` must weakly dominate every other predictor on every workload. If it does not,
  the harness has a bug. This is asserted as a test, not checked by eye.

## Non-goals

- Running real inference. Everything is CPU-only simulation of the scaling decision.
- Beating SageServe end to end. This measures forecasters under a fixed policy; it is not
  a competing serving system.
- Serving-time scheduling (batching, prefill/decode disaggregation policy). Only the
  autoscaling decision is in scope.
- Any absolute cost claim.

## Deliverables

1. `planner-bench` repository: harness, seven predictors, two policies, two trace
   loaders, scoreboard.
2. A README reporting all three hypotheses with their results, including negative ones.
3. If and only if H2 holds: an upstream Dynamo issue proposing an optional
   `predict_quantiles()` on `BasePredictor`, with the benchmark as evidence. An issue
   first, not a surprise pull request.

## Open questions for implementation

- Which published TTFT/ITL curves to calibrate the simulator against. Needs a specific
  citable source before `sim/` is written.
- Whether SageServe's simulator is decoupled enough from its own scheduler to be usable
  as a cross-check. Requires reading that repository; if it is not, the cross-check is
  dropped and the README says so.
- Worker spin-up lead time. The adjustment interval (180s) and SLA targets (TTFT 500ms,
  ITL 50ms) are settled from Dynamo's config defaults, but lead time is not in that file
  and has to be sourced from deployment docs or measured.
