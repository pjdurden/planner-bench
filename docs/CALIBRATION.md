# Calibration and the four open questions

The design spec (`docs/superpowers/specs/2026-09-01-planner-bench-design.md`) left four
questions open for implementation. This document records what was found for each, and
says plainly where a question could not be resolved rather than guessing. Retrieval date
for every source below is 2026-09-01.

## 1. Engine calibration

`planner_bench/cli.py`'s `DEFAULT_ENGINE` is:

```python
DEFAULT_ENGINE = EngineProfile(
    prefill_tokens_per_s=20000.0,
    decode_iter_s_at_batch1=0.010,
    batch_slowdown_alpha=0.02,
    max_batch_size=256,
)
```

These are placeholder numbers, not fit to a citable public source. Two candidate source
families were checked, per the brief:

- **NVIDIA Dynamo's own profiler outputs.** Dynamo's SLA planner does not ship static
  per-model, per-GPU performance constants. `components/src/dynamo/planner/core/perf_model/
  {prefill,decode}.py` fit a regression online from live `ForwardPassMetrics` observed
  during a real deployment (`PrefillRegressionModel`, `_BaseRegressionModel`); there is no
  committed table of measured numbers for a specific model and GPU anywhere in the repo.
  `components/src/dynamo/profiler/` ships config templates and sweep tooling to *produce*
  such numbers against your own cluster, not a results artifact. NVIDIA's own blog posts
  (for example "Dynamo 0.4 Delivers 4x Faster Performance," developer.nvidia.com,
  retrieved 2026-09-01) report only relative multipliers ("2.5x higher throughput on
  DeepSeek-R1 671B on GB200 NVL72," "2.36x higher throughput on Qwen3-32B") with an
  explicit disclaimer that these are not maximum-throughput or minimum-latency numbers,
  and the detailed curves that back them are rendered as images, not text or a table.
- **vLLM's published performance data.** The v0.6.0 performance update post
  (`vllm.ai/blog/2024-09-05-perf-update`, retrieved 2026-09-01) and the `docs.vllm.ai`
  performance and tuning page report throughput and TPOT improvements the same way:
  relative multipliers in prose ("2.7x higher throughput and 5x faster TPOT on Llama 8B"),
  with the supporting TTFT/TPOT-vs-concurrency curves as chart images in an appendix, not
  as extractable numeric text. Nothing in the reachable pages ties a single absolute
  prefill tokens/s figure, a decode iteration time at batch size 1, and a batch-slowdown
  coefficient to one named model on one named GPU in a form that can be quoted rather than
  read off a plot by eye.

**Conclusion: no adequate public source was found.** A source is adequate here only if it
gives all three numbers this model needs (prefill tokens/s, decode iteration time at batch
1, and a batch-slowdown-per-extra-sequence coefficient) for one model on one GPU, in a form
that can be quoted rather than estimated from a chart. Reading approximate values off an
image chart and presenting them as a calibrated source would be worse than admitting the
gap: it would carry the appearance of citation without the substance. `DEFAULT_ENGINE`
therefore keeps its placeholder values. This is stated in the README's limitations section
as well. An uncalibrated model with this caveat stated is defensible; the same numbers
presented as calibrated would not be.

This does not weaken the benchmark's central claims, because every hypothesis (H1, H2, H3)
compares predictors against each other under the same engine profile. It does mean the
absolute GPU-hours figures in any results table are not meaningful outside this repository,
only the relative ordering between rows is.

## 2. Worker spin-up lead time

Checked `components/src/dynamo/planner/config/defaults.py` directly (raw file, pinned
commit tree via the GitHub API, retrieved 2026-09-01): `SLAPlannerDefaults` sets
`throughput_adjustment_interval_seconds = 180`, `ttft_ms = 500.0`, `itl_ms = 50.0`, and
`prophet_window_size = 50`, matching what the spec already assumed. There is no field
anywhere in that class, or in `BasePlannerDefaults`, expressing a worker startup or
spin-up lead time as a number of seconds or a number of adjustment intervals.

Searched further:

- `components/src/dynamo/planner/connectors/kubernetes.py`: the Kubernetes connector
  waits on deployment readiness operationally (`wait_for_graph_deployment_ready`,
  `get_service_replica_status`, `is_deployment_ready`) rather than encoding a fixed
  duration. How long that wait actually takes depends on pod scheduling, image pull and
  model-weight load time for whatever model and hardware are deployed, none of which
  Dynamo hardcodes.
- `docs/planner/sla_planner.md` and the SLA planner deployment guides (multiple doc
  versions checked, retrieved 2026-09-01): the only interval-related knob documented is
  the adjustment interval itself, with a warning that setting it too short can let scaling
  operations overlap. No spin-up or lead-time constant is documented.
- A grace period does exist conceptually elsewhere in Dynamo (a scale-*down* cooldown
  after adding a decode worker, to let it populate its KV cache before it is reclaimed),
  but that is a different mechanism protecting a just-added worker from immediate
  scale-down, not a lead time the planner provisions ahead of.

**Conclusion: not found. Lead time is assumed to be zero** in this benchmark, matching
`RunConfig`'s current behaviour (no `spinup_intervals` field exists, and none was added).
This is recorded in the README as an assumption that favours every predictor equally
(nobody gets penalised for a lag no predictor is asked to plan around) and specifically
understates the value of multi-step forecasting: with real lead time, a one-step point
forecast is structurally insufficient no matter how accurate it is, because provisioning
decided from interval *i*'s forecast cannot be online until *i + lead time*. Assuming zero
lead time hides exactly this gap, which the benchmark otherwise cannot claim to measure
against a sourced number.

## 3. The SageServe cross-check

Cloned `shashwatj07/SageServe` (MIT license, confirmed in `LICENSE`) at
`https://github.com/shashwatj07/SageServe`, retrieved 2026-09-01, and read the simulator
directly rather than running it, per instruction (a results run for this benchmark is
executing on this machine right now).

Findings:

- SageServe's simulator (`simulator.py`, `TraceSimulator`) is a discrete-event simulator
  descended from the Splitwise simulator, operating on individual `Request` objects with
  arrival timestamps, not on binned (rate, isl, osl) intervals the way this benchmark's
  `IntervalSeries` does. It is driven through Hydra configuration (`configs/config.yaml`,
  with sub-trees for `cluster`, `trace`, `router`, `arbiter`, `application`, `model_repo`,
  `hardware_repo`, `performance_model`, `start_state`) via `run.py`, not through a small
  Python API.
- Scaling decisions are made by an `Arbiter` (`arbiter.py`), which **is** an abstract base
  class (`Arbiter(ABC)`) with a `scale()` method, and SageServe already ships several
  concrete arbiters selectable purely by config
  (`GlobalArbiterAwareShortTermArbiter`, `GlobalAribiterMemoryUtilizationScaling`,
  `GlobalArbiterARIMAChecking`, `ChironArbiter`, and a `NoOpArbiter`/`BasicArbiter` pair).
  The README's own run examples select between them with
  `controller.regions.N.arbiter=<name>` on the command line.
- That means **yes, the simulator can in principle be driven independently of its own
  scheduler**: the arbiter is the exact plug point that decides worker counts, and it is
  already designed to be swapped. This is the one condition Step 3 of the brief asked
  about, and the answer is yes, not no.

What a real cross-check would concretely require, none of which was attempted here:

1. **A request-level trace adapter.** This benchmark's traces are binned to 180-second
   intervals of (request_rate, isl, osl). SageServe's `trace.py` expects individual
   requests with arrival timestamps, region and model routing metadata. Feeding the same
   BurstGPT workload through both simulators means either synthesizing per-request arrivals
   from the binned rate (a Poisson draw per interval, which introduces its own randomness
   not present in the original per-request trace) or reloading BurstGPT at the request
   level a second time, in SageServe's own trace format.
2. **A custom `Arbiter` subclass** that does not compute its own scaling decision but
   instead plays back the worker counts this benchmark's `PointPolicy` or `QuantilePolicy`
   already computed per interval, calling SageServe's own `allocate`/`deallocate` on that
   schedule. This is the actual cross-check: same provisioning plan, replayed through an
   independently written serving model, to see whether the achieved TTFT/ITL and the
   resulting SLO verdicts agree with what `sim.py`'s analytic model predicted for the same
   plan.
3. **A Hydra config tree** (cluster SKUs, hardware repo, model repo, performance model)
   describing the same engine profile this benchmark uses, so that the two simulators are
   at least notionally modeling the same hardware rather than two different assumed
   engines. SageServe's own performance model (`performance_model: db` in the default
   config) is a lookup-table/regression model over its own hardware repo, not this
   benchmark's closed-form `EngineProfile`; reconciling the two, or accepting that they
   diverge and reporting the divergence, is itself a design decision the cross-check would
   need to make explicit.

None of this was built or run in this task. The cross-check is not quietly dropped: it is
feasible in principle (the arbiter abstraction exists precisely for this), scoped
concretely above, and deferred as a follow-up rather than attempted under machine load
mid-run. The README's limitations section states this status.

## 4. `BurstGPT_1` versus `BurstGPT_without_fails_1`

Both files are present in `data/cache/`. The headline workload uses
`BurstGPT_without_fails_1.csv`. Checked directly against `BurstGPT_1.csv` (the
with-failures file, 1,429,737 data rows):

```
$ awk -F',' 'NR>1{total++; if($3==0 && $4==0) zero++} \
    END{printf "total=%d zero=%d pct=%.3f%%\n", total, zero, 100*zero/total}' \
    data/cache/BurstGPT_1.csv
total=1429737 zero=25427 pct=1.778%
```

1.8% of rows in `BurstGPT_1.csv` carry zero request and response tokens: a logged failure
(the request arrived and was recorded, but no tokens were produced). Once those rows are
binned into 180-second intervals by `planner_bench/traces/burstgpt.py`, some intervals end
up with only zero-token rows, which is a request rate greater than zero but a mean ISL and
OSL of zero for that interval, i.e. work that arrived but has no length to provision
against.

Before the fix already present in `planner_bench/policy.py` (`PointPolicy._size`), a
per-engine rate of zero (which is what an ISL or OSL of exactly zero produces from
`engine.prefill_rps`/`decode_rps`) was treated identically to "the SLA is unmeetable at
this sequence length," raising rather than provisioning the floor. That conflated two very
different situations: a genuinely unmeetable SLA (long sequences that no worker count can
serve within the TTFT/ITL target) and simply no real work in the interval. The current code
distinguishes them explicitly:

```python
if per_engine_rps <= 0:
    if seq_len <= 0:
        # No work of this kind in the interval ... not an unmeetable SLA.
        return self.min_workers
    raise ValueError(...)
```

but the underlying data problem remains: 114 such zero-work intervals exist in
`BurstGPT_1.csv`'s binned series, each one a request-rate blip with no real token content
behind it. Scoring against them would still count as "intervals" in the trace even though
they carry no genuine serving decision, diluting the signal this benchmark exists to
measure. `BurstGPT_without_fails_1.csv` filters those failed, zero-token requests out at
the source, so the headline workload is built from it instead. `BurstGPT_1.csv` remains
available in `data/cache/` and loadable through the same `load_burstgpt()` function for
anyone who wants to see the with-failures picture, including the interaction with the
now-fixed zero-work handling above.
