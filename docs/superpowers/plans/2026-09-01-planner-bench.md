# planner-bench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a benchmark that scores LLM-serving autoscaling forecasters on GPU-hours and SLO violations rather than forecast error, and use it to test three hypotheses about NVIDIA Dynamo's SLA Planner predictor interface.

**Architecture:** A trace is binned into 180-second intervals. At each boundary a predictor sees only history and emits a forecast; a policy turns that forecast into prefill and decode worker counts using Dynamo's own SLA math; an analytic simulator replays the interval's actual arrivals against that capacity and reports achieved TTFT, ITL and GPU-seconds. Predictors never see the future, the simulator always sees ground truth, and that split is what makes this a decision benchmark rather than a forecasting benchmark.

**Tech Stack:** Python 3.12, uv, numpy, pandas, pytest, pmdarima, filterpy, prophet, timesfm (optional extra), chronos-forecasting (optional extra).

**Spec:** `docs/superpowers/specs/2026-09-01-planner-bench-design.md`

## Global Constraints

- Python `>=3.10`, developed on 3.12. Environment via `uv venv`.
- All model inference is CPU-only. Always pass `device="cpu"`; never `"cuda"`.
- Our code is MIT. The one vendored Dynamo file keeps its Apache-2.0 header and attribution verbatim.
- TimesFM weights are non-commercial and non-production. `timesfm` and `chronos` are optional extras, never hard dependencies.
- Dynamo defaults, used as our defaults: `throughput_adjustment_interval_seconds = 180`, `ttft_ms = 500.0`, `itl_ms = 50.0`, `prophet_window_size = 50`.
- ARIMA is Dynamo's shipped default (`load_predictor = "arima"`) and is therefore the incumbent to beat, not `constant`.
- No absolute cost claims anywhere in the repo. No dollar figures. Relative results only.
- No em dashes in any prose that ships in the repo (README, docstrings, scoreboard).
- Everything is deterministic: fixed seeds, no wall-clock or network access inside tests.
- Commits are signed. The repo is already configured with `user.signingkey=~/.claude/oss-scan/sign_key` and `commit.gpgsign=true`.
- Results are reported per workload, never pooled across workloads.

## File Structure

```
planner_bench/
  __init__.py
  types.py                  IntervalSeries, Forecast, Provision, IntervalResult dataclasses
  engine.py                 EngineProfile: closed-form per-engine capacity model
  policy.py                 point and quantile policies: Forecast -> Provision
  sim.py                    analytic serving model: Provision + actuals -> IntervalResult
  score.py                  aggregate metrics, SLO-matched comparison
  runner.py                 the interval loop that wires everything together
  cli.py                    command line entry point
  traces/
    __init__.py
    synthetic.py            deterministic burst trace used as a test fixture
    burstgpt.py             BurstGPT CSV loader
  predictors/
    __init__.py
    vendored_base.py        BasePredictor copied verbatim from Dynamo (Apache-2.0)
    registry.py             name -> predictor class
    simple.py               constant, oracle
    classical.py            arima, kalman, prophet
    tsfm.py                 timesfm, chronos (optional imports)
    multivariate.py         MultivariatePredictor protocol + timesfm_mv
tests/
  ...mirrors the above, one test module per source module
```

Files that change together live together: each predictor family is one file, and the four pipeline stages (engine, policy, sim, score) are separate because a reviewer can reject one without touching the others.

---

### Task 1: Project scaffold and the engine capacity model

The capacity model is the foundation every later task depends on, so it ships first with the scaffold that carries it.

**Files:**
- Create: `pyproject.toml`, `planner_bench/__init__.py`, `planner_bench/types.py`, `planner_bench/engine.py`
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `EngineProfile` with methods `prefill_rps(isl: float, ttft_sla_s: float) -> float`, `decode_rps(osl: float, itl_sla_s: float) -> float`, `iter_time_s(batch: int) -> float`, `max_batch_within_itl(itl_sla_s: float) -> int`. Dataclasses `Forecast`, `Provision`, `IntervalResult` in `types.py`.

The two formulas mirror Dynamo's `perf_model/prefill.py` and `perf_model/decode.py`.

Prefill: one request of `isl` tokens takes `S = isl / prefill_tokens_per_s` to serve. To hold TTFT under the target we may spend at most `W = ttft_sla - S` waiting. Treating one engine as M/M/1, `W = rho * S / (1 - rho)`, so `rho = W / (S + W)` and the sustainable rate is `rho / S`.

Decode: iteration wall time grows with batch size, `t_iter(b) = decode_iter_s_at_batch1 * (1 + alpha * (b - 1))`. ITL is exactly `t_iter(b)`, so the largest batch within the ITL target is the largest `b` with `t_iter(b) <= itl_sla`. Then Little's law gives the engine rate, which is the same relation Dynamo documents in `find_best_engine_decode_rps`: `engine_rps = best_batch_size / (osl * t_iter(best_batch_size))`.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "planner-bench"
version = "0.1.0"
description = "Benchmark LLM-serving autoscaling forecasters on GPU-hours and SLO violations, not forecast error."
requires-python = ">=3.10"
dependencies = ["numpy>=1.26", "pandas>=2.0"]

[project.optional-dependencies]
classical = ["pmdarima>=2.0", "filterpy>=1.4", "prophet>=1.1"]
timesfm = ["timesfm[torch]>=3.0.0"]
chronos = ["chronos-forecasting>=1.4"]
dev = ["pytest>=8.0"]

[project.scripts]
planner-bench = "planner_bench.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_engine.py`:

```python
import math
import pytest
from planner_bench.engine import EngineProfile

PROFILE = EngineProfile(
    prefill_tokens_per_s=20000.0,
    decode_iter_s_at_batch1=0.010,
    batch_slowdown_alpha=0.02,
    max_batch_size=256,
)


def test_prefill_rps_is_zero_when_service_time_exceeds_sla():
    # 40000 tokens at 20000 tok/s takes 2.0s, which already blows a 0.5s TTFT target.
    assert PROFILE.prefill_rps(isl=40000, ttft_sla_s=0.5) == 0.0


def test_prefill_rps_matches_closed_form():
    isl, ttft = 2000.0, 0.5
    s = isl / 20000.0                 # 0.1s service time
    w = ttft - s                      # 0.4s of allowed queueing
    rho = w / (s + w)                 # 0.8
    assert PROFILE.prefill_rps(isl, ttft) == pytest.approx(rho / s)


def test_prefill_rps_rises_as_the_ttft_target_loosens():
    tight = PROFILE.prefill_rps(isl=2000, ttft_sla_s=0.5)
    loose = PROFILE.prefill_rps(isl=2000, ttft_sla_s=1.0)
    assert loose > tight


def test_max_batch_within_itl_is_the_largest_batch_meeting_the_target():
    # t_iter(b) = 0.010 * (1 + 0.02*(b-1)); ITL 50ms allows 1+0.02(b-1) <= 5 -> b <= 201
    assert PROFILE.max_batch_within_itl(itl_sla_s=0.050) == 201


def test_max_batch_is_clamped_by_engine_concurrency():
    small = EngineProfile(20000.0, 0.010, 0.0, max_batch_size=8)
    assert small.max_batch_within_itl(itl_sla_s=0.050) == 8


def test_max_batch_is_zero_when_even_batch_one_misses_itl():
    slow = EngineProfile(20000.0, 0.100, 0.02, max_batch_size=256)
    assert slow.max_batch_within_itl(itl_sla_s=0.050) == 0


def test_decode_rps_follows_littles_law():
    osl, itl = 200.0, 0.050
    b = PROFILE.max_batch_within_itl(itl)
    expected = b / (osl * PROFILE.iter_time_s(b))
    assert PROFILE.decode_rps(osl, itl) == pytest.approx(expected)


def test_decode_rps_falls_as_outputs_get_longer():
    assert PROFILE.decode_rps(400, 0.050) < PROFILE.decode_rps(200, 0.050)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.engine'`

- [ ] **Step 4: Write `planner_bench/types.py`**

```python
"""Shared dataclasses. Kept free of logic so every other module can import them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntervalSeries:
    """A trace binned to fixed intervals.

    All three lists have the same length. Index i covers the interval starting
    at ``i * interval_s`` seconds from the start of the trace.
    """

    name: str
    interval_s: float
    request_rate: list[float]   # requests per second during the interval
    isl: list[float]            # mean input sequence length during the interval
    osl: list[float]            # mean output sequence length during the interval

    def __len__(self) -> int:
        return len(self.request_rate)

    def __post_init__(self) -> None:
        if not (len(self.request_rate) == len(self.isl) == len(self.osl)):
            raise ValueError("request_rate, isl and osl must be the same length")
        if self.interval_s <= 0:
            raise ValueError("interval_s must be positive")


@dataclass(frozen=True)
class Forecast:
    """What a predictor produced for one interval.

    ``rate_quantiles`` maps quantile level to predicted request rate. It is empty
    for predictors that cannot express uncertainty, which is the point of H2.
    """

    rate: float
    isl: float
    osl: float
    rate_quantiles: dict[float, float] | None = None


@dataclass(frozen=True)
class Provision:
    n_prefill: int
    n_decode: int

    @property
    def total_workers(self) -> int:
        return self.n_prefill + self.n_decode


@dataclass(frozen=True)
class IntervalResult:
    index: int
    provision: Provision
    achieved_ttft_s: float
    achieved_itl_s: float
    ttft_violated: bool
    itl_violated: bool
    requests: float          # requests that arrived during the interval
    gpu_seconds: float

    @property
    def violated(self) -> bool:
        return self.ttft_violated or self.itl_violated
```

- [ ] **Step 5: Write `planner_bench/engine.py`**

```python
"""Closed-form capacity model for a single serving engine (one GPU worker).

Mirrors the structure of NVIDIA Dynamo's planner performance model:
prefill capacity is bounded by a TTFT target, decode capacity is derived from a
batch size that meets an ITL target via Little's law. See
``components/src/dynamo/planner/core/perf_model/{prefill,decode}.py`` upstream.

This is an analytic approximation, not a simulation of a real engine. See the
fidelity section of the README.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineProfile:
    """Capacity of one engine.

    prefill_tokens_per_s:    sustained prefill throughput of one engine
    decode_iter_s_at_batch1: decode iteration wall time at batch size 1
    batch_slowdown_alpha:    per-extra-sequence slowdown of a decode iteration
    max_batch_size:          engine concurrency limit (Dynamo's max_num_seqs)
    """

    prefill_tokens_per_s: float
    decode_iter_s_at_batch1: float
    batch_slowdown_alpha: float
    max_batch_size: int

    def prefill_service_time_s(self, isl: float) -> float:
        """Time to prefill one request of ``isl`` tokens on an idle engine."""
        return isl / self.prefill_tokens_per_s

    def prefill_rps(self, isl: float, ttft_sla_s: float) -> float:
        """Requests per second one prefill engine sustains within the TTFT target.

        Treats the engine as M/M/1. With service time S, waiting time under
        utilisation rho is ``rho * S / (1 - rho)``. Allowing at most
        ``W = ttft_sla - S`` of waiting gives ``rho = W / (S + W)`` and a
        sustainable rate of ``rho / S``.
        """
        s = self.prefill_service_time_s(isl)
        if s <= 0:
            return 0.0
        w = ttft_sla_s - s
        if w <= 0:
            return 0.0  # cannot meet the target even with zero queueing
        rho = w / (s + w)
        return rho / s

    def iter_time_s(self, batch: int) -> float:
        """Decode iteration wall time at a given batch size."""
        if batch <= 0:
            return self.decode_iter_s_at_batch1
        return self.decode_iter_s_at_batch1 * (1.0 + self.batch_slowdown_alpha * (batch - 1))

    def max_batch_within_itl(self, itl_sla_s: float) -> int:
        """Largest decode batch whose iteration time still meets the ITL target."""
        if self.iter_time_s(1) > itl_sla_s:
            return 0
        if self.batch_slowdown_alpha <= 0:
            return self.max_batch_size
        limit = 1 + int(
            (itl_sla_s / self.decode_iter_s_at_batch1 - 1.0) / self.batch_slowdown_alpha
        )
        return max(0, min(limit, self.max_batch_size))

    def decode_rps(self, osl: float, itl_sla_s: float) -> float:
        """Requests per second one decode engine sustains within the ITL target.

        Little's law, matching Dynamo's ``find_best_engine_decode_rps``:
        ``engine_rps = best_batch_size / (osl * wall_time_per_iter)``.
        """
        b = self.max_batch_within_itl(itl_sla_s)
        if b <= 0 or osl <= 0:
            return 0.0
        return b / (osl * self.iter_time_s(b))
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/test_engine.py -v`
Expected: 8 passed

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml planner_bench/ tests/
git commit -m "feat: engine capacity model with TTFT-bounded prefill and Little's law decode"
```

---

### Task 2: Interval series and the synthetic burst trace

**Files:**
- Create: `planner_bench/traces/__init__.py`, `planner_bench/traces/synthetic.py`
- Test: `tests/test_synthetic_trace.py`

**Interfaces:**
- Consumes: `IntervalSeries` from `planner_bench.types`.
- Produces: `step_burst(n_intervals: int = 40, base_rate: float = 2.0, burst_rate: float = 20.0, burst_start: int = 20, burst_len: int = 5, isl: float = 2000.0, osl: float = 200.0, interval_s: float = 180.0) -> IntervalSeries`.

This trace is the fixture that makes the simulator assertable in closed form: rate is piecewise constant, so the correct provisioning for every interval can be computed by hand.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_synthetic_trace.py`:

```python
from planner_bench.traces.synthetic import step_burst


def test_step_burst_has_the_requested_length():
    ts = step_burst(n_intervals=40)
    assert len(ts) == 40
    assert ts.interval_s == 180.0


def test_step_burst_is_flat_outside_the_burst():
    ts = step_burst(n_intervals=40, base_rate=2.0, burst_start=20, burst_len=5)
    assert ts.request_rate[:20] == [2.0] * 20
    assert ts.request_rate[25:] == [2.0] * 15


def test_step_burst_raises_the_rate_during_the_burst():
    ts = step_burst(base_rate=2.0, burst_rate=20.0, burst_start=20, burst_len=5)
    assert ts.request_rate[20:25] == [20.0] * 5


def test_step_burst_holds_isl_and_osl_constant():
    ts = step_burst(isl=2000.0, osl=200.0)
    assert set(ts.isl) == {2000.0}
    assert set(ts.osl) == {200.0}


def test_step_burst_is_deterministic():
    assert step_burst() == step_burst()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_synthetic_trace.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.traces'`

- [ ] **Step 3: Write `planner_bench/traces/__init__.py`**

```python
from planner_bench.traces.synthetic import step_burst

__all__ = ["step_burst"]
```

- [ ] **Step 4: Write `planner_bench/traces/synthetic.py`**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_synthetic_trace.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add planner_bench/traces tests/test_synthetic_trace.py
git commit -m "feat: synthetic step-burst trace fixture"
```

---

### Task 3: Vendor Dynamo's BasePredictor, plus constant and oracle

**Files:**
- Create: `planner_bench/predictors/__init__.py`, `planner_bench/predictors/vendored_base.py`, `planner_bench/predictors/simple.py`, `planner_bench/predictors/registry.py`, `docs/UPSTREAM.md`
- Test: `tests/test_predictors_contract.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `BasePredictor` (abstract, with `add_data_point(value: float) -> None`, `get_last_value() -> float`, `predict_next() -> float`, `reset_idle_skip() -> None`, attribute `minimum_data_points`), `ConstantPredictor`, `OraclePredictor` (with `set_future(values: list[float]) -> None`), and `get_predictor(name: str) -> type[BasePredictor]`.

`vendored_base.py` is a verbatim copy of the `BasePredictor` class from Dynamo's `components/src/dynamo/planner/core/load/predictors.py`, Apache-2.0, with its upstream header preserved and the Dynamo-internal imports (`PlannerConfig`, `configure_dynamo_logging`) stripped since we do not depend on the Dynamo package. Record the exact upstream commit SHA in `docs/UPSTREAM.md`.

Preserving upstream's two quirks matters, because a predictor that only works without them is not actually drop-in:
1. `add_data_point` coerces NaN to 0.
2. Leading zeros are skipped until the first non-zero value is seen, so a predictor's buffer does not start with a run of deployment idle.

- [ ] **Step 1: Record the upstream pin**

Run and paste the SHA into `docs/UPSTREAM.md`:

```bash
gh api repos/ai-dynamo/dynamo/commits?path=components/src/dynamo/planner/core/load/predictors.py'&'per_page=1 --jq '.[0].sha'
```

`docs/UPSTREAM.md` content:

```markdown
# Vendored upstream code

`planner_bench/predictors/vendored_base.py` contains the `BasePredictor` class
copied from NVIDIA Dynamo, Apache-2.0.

- Source: `components/src/dynamo/planner/core/load/predictors.py`
- Repo: https://github.com/ai-dynamo/dynamo
- Pinned commit: <SHA from the command above>

Changes from upstream: Dynamo-internal imports (`PlannerConfig`,
`configure_dynamo_logging`) removed, because planner-bench does not depend on the
Dynamo package. The method bodies are unmodified.

`tests/test_predictors_contract.py::test_vendored_base_matches_upstream` fetches
the pinned file and asserts our copy still matches. It is marked `network` and
skipped by default.
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_predictors_contract.py`:

```python
import pytest
from planner_bench.predictors import get_predictor
from planner_bench.predictors.simple import ConstantPredictor, OraclePredictor

CONTRACT_PREDICTORS = ["constant"]


@pytest.mark.parametrize("name", CONTRACT_PREDICTORS)
def test_registry_returns_a_class_for_each_name(name):
    assert issubclass(get_predictor(name), object)


def test_unknown_predictor_name_raises():
    with pytest.raises(KeyError):
        get_predictor("does-not-exist")


def test_nan_is_coerced_to_zero():
    p = ConstantPredictor()
    p.add_data_point(5.0)
    p.add_data_point(float("nan"))
    assert p.get_last_value() == 0.0


def test_leading_zeros_are_skipped_until_first_nonzero():
    p = ConstantPredictor()
    p.add_data_point(0.0)
    p.add_data_point(0.0)
    assert p.data_buffer == []
    p.add_data_point(3.0)
    p.add_data_point(0.0)
    assert p.data_buffer == [3.0, 0.0]


def test_reset_idle_skip_restores_the_skipping_behaviour():
    p = ConstantPredictor()
    p.add_data_point(3.0)
    p.reset_idle_skip()
    p.add_data_point(0.0)
    assert p.data_buffer == [3.0]


def test_get_last_value_on_empty_buffer_is_zero():
    assert ConstantPredictor().get_last_value() == 0.0


def test_constant_predicts_the_last_value():
    p = ConstantPredictor()
    for v in (1.0, 2.0, 7.0):
        p.add_data_point(v)
    assert p.predict_next() == 7.0


def test_oracle_predicts_the_interval_it_is_being_asked_about():
    """Mirrors the runner: consume interval k-1's actual, then forecast interval k."""
    actuals = [10.0, 20.0, 30.0]
    p = OraclePredictor()
    p.set_future(actuals)
    p.add_data_point(actuals[0])      # consumed interval 0
    assert p.predict_next() == 20.0   # now forecasting interval 1
    p.add_data_point(actuals[1])
    assert p.predict_next() == 30.0


def test_oracle_falls_back_to_last_value_past_the_end_of_the_future():
    p = OraclePredictor()
    p.set_future([10.0, 20.0])
    p.add_data_point(10.0)
    p.add_data_point(20.0)            # consumed 2, there is no _future[2]
    assert p.predict_next() == 20.0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_predictors_contract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.predictors'`

- [ ] **Step 4: Write `planner_bench/predictors/vendored_base.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Copied verbatim from ai-dynamo/dynamo
# components/src/dynamo/planner/core/load/predictors.py
# with Dynamo-internal imports removed. See docs/UPSTREAM.md for the pinned commit.

import math
from abc import ABC, abstractmethod
from typing import Any


class BasePredictor(ABC):
    """Base class for all load predictors"""

    def __init__(self, minimum_data_points: int = 5) -> None:
        self.minimum_data_points = minimum_data_points
        self.data_buffer: list[Any] = []
        # Even if we preload historical data, we still want to ignore the initial
        # post-deployment idle period (a run of zeros) until we see the first
        # non-zero datapoint from live traffic.
        self._seen_nonzero_since_idle_reset = False

    def reset_idle_skip(self) -> None:
        """Reset idle-period skipping state (e.g., after warmup, before live)."""
        self._seen_nonzero_since_idle_reset = False

    def add_data_point(self, value: float) -> None:
        """Add new data point to the buffer"""
        if math.isnan(value):
            value = 0

        if value == 0 and not self._seen_nonzero_since_idle_reset:
            # Skip the beginning idle period (leading zeros) even if data_buffer
            # is pre-warmed with historical data.
            return

        if value != 0:
            self._seen_nonzero_since_idle_reset = True

        self.data_buffer.append(value)

    def get_last_value(self) -> float:
        """Get the last value from the buffer"""
        if not self.data_buffer:
            return 0
        return self.data_buffer[-1]

    @abstractmethod
    def predict_next(self) -> float:
        """Predict the next value"""
        pass
```

Note the NaN case: upstream sets `value = 0`, and the leading-zero skip then applies to it. `test_nan_is_coerced_to_zero` feeds a non-zero first so the zero is appended rather than skipped.

- [ ] **Step 5: Write `planner_bench/predictors/simple.py`**

```python
"""Reference predictors that bracket the benchmark.

``constant`` is the do-nothing baseline. ``oracle`` has perfect foresight of the
next interval and is the upper bound on what any forecaster can achieve. The gap
between them is the total headroom available to forecasting on a workload.
"""

from __future__ import annotations

from planner_bench.predictors.vendored_base import BasePredictor


class ConstantPredictor(BasePredictor):
    """Predict the next value to equal the most recent one."""

    def __init__(self) -> None:
        super().__init__(minimum_data_points=1)

    def predict_next(self) -> float:
        return self.get_last_value()


class OraclePredictor(BasePredictor):
    """Perfect foresight. Not a forecaster; an upper bound.

    ``set_future`` is called by the runner before the loop starts. The predictor
    returns the actual value of the interval it is being asked about, tracked by
    how many data points it has consumed.
    """

    def __init__(self) -> None:
        super().__init__(minimum_data_points=1)
        self._future: list[float] = []
        self._consumed = 0

    def set_future(self, values: list[float]) -> None:
        self._future = list(values)
        self._consumed = 0

    def add_data_point(self, value: float) -> None:
        super().add_data_point(value)
        # Counts intervals consumed, not buffer length: the base class skips leading
        # zeros, and desyncing from the interval index would break the lookup below.
        self._consumed += 1

    def predict_next(self) -> float:
        # After consuming interval k-1, the runner asks about interval k.
        idx = self._consumed
        if 0 <= idx < len(self._future):
            return self._future[idx]
        return self.get_last_value()
```

- [ ] **Step 6: Write `planner_bench/predictors/registry.py`**

```python
"""Name to predictor class. Optional predictors are imported lazily so that
missing extras produce a clear error only when that predictor is requested."""

from __future__ import annotations

from planner_bench.predictors.vendored_base import BasePredictor

_BUILTIN: dict[str, str] = {
    "constant": "planner_bench.predictors.simple:ConstantPredictor",
    "oracle": "planner_bench.predictors.simple:OraclePredictor",
}


def get_predictor(name: str) -> type[BasePredictor]:
    """Resolve a predictor name to its class, importing lazily."""
    if name not in _BUILTIN:
        raise KeyError(f"unknown predictor {name!r}; known: {sorted(_BUILTIN)}")
    import importlib

    module_path, _, cls_name = _BUILTIN[name].partition(":")
    return getattr(importlib.import_module(module_path), cls_name)


def register(name: str, target: str) -> None:
    """Register a predictor as 'module.path:ClassName'."""
    _BUILTIN[name] = target


def available() -> list[str]:
    return sorted(_BUILTIN)
```

- [ ] **Step 7: Write `planner_bench/predictors/__init__.py`**

```python
from planner_bench.predictors.registry import available, get_predictor, register
from planner_bench.predictors.vendored_base import BasePredictor

__all__ = ["BasePredictor", "available", "get_predictor", "register"]
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `uv run pytest tests/test_predictors_contract.py -v`
Expected: 10 passed

- [ ] **Step 9: Add the upstream drift test**

Append to `tests/test_predictors_contract.py`:

```python
import base64
import json
import subprocess
from pathlib import Path


@pytest.mark.network
def test_vendored_base_matches_upstream():
    """Our copy of BasePredictor must still match the pinned upstream file.

    Skipped by default. Run with: pytest -m network
    """
    sha = None
    for line in Path("docs/UPSTREAM.md").read_text().splitlines():
        if line.startswith("- Pinned commit:"):
            sha = line.split(":", 1)[1].strip()
    assert sha and sha != "<SHA from the command above>", "pin a real commit in docs/UPSTREAM.md"

    out = subprocess.run(
        ["gh", "api", f"repos/ai-dynamo/dynamo/contents/components/src/dynamo/planner/"
         f"core/load/predictors.py?ref={sha}"],
        capture_output=True, text=True, check=True,
    )
    upstream = base64.b64decode(json.loads(out.stdout)["content"]).decode()

    ours = Path("planner_bench/predictors/vendored_base.py").read_text()
    body = upstream.split("class BasePredictor(ABC):", 1)[1].split("\nclass ", 1)[0]
    assert body.strip() in ours, "vendored BasePredictor has drifted from upstream"
```

Add to `pyproject.toml`:

```toml
[tool.pytest.ini_options]
markers = ["network: hits the network, deselected by default"]
addopts = "-m 'not network'"
```

- [ ] **Step 10: Run the full suite**

Run: `uv run pytest -v`
Expected: all pass, the network test deselected.

- [ ] **Step 11: Commit**

```bash
git add planner_bench/predictors docs/UPSTREAM.md tests/test_predictors_contract.py pyproject.toml
git commit -m "feat: vendor Dynamo BasePredictor, add constant and oracle predictors"
```

---

### Task 4: Classical predictors (arima, kalman, prophet)

**Files:**
- Create: `planner_bench/predictors/classical.py`
- Modify: `planner_bench/predictors/registry.py` (add three entries to `_BUILTIN`)
- Test: `tests/test_classical_predictors.py`

**Interfaces:**
- Consumes: `BasePredictor` from `planner_bench.predictors.vendored_base`.
- Produces: `ARIMAPredictor`, `KalmanPredictor`, `ProphetPredictor`, all registered under `"arima"`, `"kalman"`, `"prophet"`.

These wrap the same libraries Dynamo uses (`pmdarima`, `filterpy`, `prophet`). Each must fall back to the last observed value when it has fewer than `minimum_data_points` samples or when the underlying fit raises, because a predictor that throws during a burst would silently become the best or worst performer for the wrong reason.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_classical_predictors.py`:

```python
import pytest

pytest.importorskip("pmdarima")
pytest.importorskip("filterpy")
pytest.importorskip("prophet")

from planner_bench.predictors.classical import (  # noqa: E402
    ARIMAPredictor, KalmanPredictor, ProphetPredictor,
)

CLASSES = [ARIMAPredictor, KalmanPredictor, ProphetPredictor]


@pytest.mark.parametrize("cls", CLASSES)
def test_falls_back_to_last_value_before_minimum_data_points(cls):
    p = cls()
    p.add_data_point(4.0)
    assert p.predict_next() == 4.0


@pytest.mark.parametrize("cls", CLASSES)
def test_predicts_a_finite_non_negative_number_on_a_ramp(cls):
    p = cls()
    for v in range(1, 40):
        p.add_data_point(float(v))
    out = p.predict_next()
    assert out == out and out != float("inf")  # not NaN, not inf
    assert out >= 0.0


@pytest.mark.parametrize("cls", CLASSES)
def test_tracks_a_constant_series(cls):
    p = cls()
    for _ in range(40):
        p.add_data_point(5.0)
    assert p.predict_next() == pytest.approx(5.0, rel=0.25)


@pytest.mark.parametrize("cls", CLASSES)
def test_never_raises_on_a_degenerate_series(cls):
    p = cls()
    for v in [1.0] + [0.0] * 30:
        p.add_data_point(v)
    p.predict_next()  # must not raise
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_classical_predictors.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.predictors.classical'`

- [ ] **Step 3: Write `planner_bench/predictors/classical.py`**

```python
"""The three non-trivial predictors Dynamo ships, wrapped over the same libraries.

Every one of them falls back to the last observed value rather than raising. A
predictor that throws mid-run would distort the benchmark for a reason that has
nothing to do with forecast quality.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np

from planner_bench.predictors.vendored_base import BasePredictor

logger = logging.getLogger(__name__)


class ARIMAPredictor(BasePredictor):
    """Auto-ARIMA, the predictor Dynamo uses by default."""

    def __init__(self, minimum_data_points: int = 5) -> None:
        super().__init__(minimum_data_points=minimum_data_points)

    def predict_next(self) -> float:
        if len(self.data_buffer) < self.minimum_data_points:
            return self.get_last_value()
        import pmdarima

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = pmdarima.auto_arima(
                    np.asarray(self.data_buffer, dtype=float),
                    seasonal=False, suppress_warnings=True, error_action="ignore",
                )
                value = float(model.predict(n_periods=1)[0])
        except Exception:
            logger.debug("arima fit failed, falling back to last value", exc_info=True)
            return self.get_last_value()
        return _sanitise(value, self.get_last_value())


class KalmanPredictor(BasePredictor):
    """Local linear trend Kalman filter: fast online forecasting with smoothing."""

    def __init__(self, minimum_data_points: int = 5) -> None:
        super().__init__(minimum_data_points=minimum_data_points)

    def predict_next(self) -> float:
        if len(self.data_buffer) < self.minimum_data_points:
            return self.get_last_value()
        from filterpy.kalman import KalmanFilter

        try:
            kf = KalmanFilter(dim_x=2, dim_z=1)
            kf.x = np.array([[float(self.data_buffer[0])], [0.0]])
            kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])   # level + trend
            kf.H = np.array([[1.0, 0.0]])
            kf.P *= 1000.0
            kf.R = np.array([[1.0]])
            kf.Q = np.eye(2) * 0.01
            for v in self.data_buffer:
                kf.predict()
                kf.update(np.array([[float(v)]]))
            kf.predict()
            value = float(kf.x[0, 0])
        except Exception:
            logger.debug("kalman failed, falling back to last value", exc_info=True)
            return self.get_last_value()
        return _sanitise(value, self.get_last_value())


class ProphetPredictor(BasePredictor):
    """Prophet over a synthetic daily index. Window matches Dynamo's default of 50."""

    def __init__(self, minimum_data_points: int = 5, window_size: int = 50) -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self.window_size = window_size

    def predict_next(self) -> float:
        if len(self.data_buffer) < self.minimum_data_points:
            return self.get_last_value()
        import pandas as pd
        from prophet import Prophet

        window = self.data_buffer[-self.window_size:]
        try:
            df = pd.DataFrame({
                "ds": pd.date_range("2020-01-01", periods=len(window), freq="D"),
                "y": [float(v) for v in window],
            })
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = Prophet(
                    daily_seasonality=False, weekly_seasonality=False,
                    yearly_seasonality=False, uncertainty_samples=0,
                )
                model.fit(df)
                future = model.make_future_dataframe(periods=1, freq="D")
                value = float(model.predict(future)["yhat"].iloc[-1])
        except Exception:
            logger.debug("prophet failed, falling back to last value", exc_info=True)
            return self.get_last_value()
        return _sanitise(value, self.get_last_value())


def _sanitise(value: float, fallback: float) -> float:
    """Reject NaN, inf and negative rates; clamp to a non-negative finite number."""
    if not np.isfinite(value):
        return fallback
    return max(0.0, value)
```

- [ ] **Step 4: Register them**

In `planner_bench/predictors/registry.py`, add to `_BUILTIN`:

```python
    "arima": "planner_bench.predictors.classical:ARIMAPredictor",
    "kalman": "planner_bench.predictors.classical:KalmanPredictor",
    "prophet": "planner_bench.predictors.classical:ProphetPredictor",
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_classical_predictors.py -v`
Expected: 12 passed (4 tests x 3 classes). Prophet is slow; this may take a minute.

- [ ] **Step 6: Commit**

```bash
git add planner_bench/predictors tests/test_classical_predictors.py
git commit -m "feat: arima, kalman and prophet predictors matching Dynamo's set"
```

---

### Task 5: Point provisioning policy

**Files:**
- Create: `planner_bench/policy.py`
- Test: `tests/test_policy.py`

**Interfaces:**
- Consumes: `EngineProfile` from `planner_bench.engine`, `Forecast` and `Provision` from `planner_bench.types`.
- Produces: `SlaTargets(ttft_s: float = 0.5, itl_s: float = 0.05)`, `PointPolicy(engine: EngineProfile, targets: SlaTargets, headroom: float = 1.0, min_workers: int = 1)` with `provision(forecast: Forecast) -> Provision`.

`headroom` multiplies the forecast rate before sizing. It is the knob the scoring stage sweeps to equalise SLO violation rate across predictors before comparing GPU-hours.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_policy.py`:

```python
import math
import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, SlaTargets
from planner_bench.types import Forecast

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(ttft_s=0.5, itl_s=0.05)


def test_provision_matches_ceil_of_rate_over_engine_capacity():
    pol = PointPolicy(ENGINE, TARGETS)
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0)
    p = pol.provision(fc)
    assert p.n_prefill == math.ceil(10.0 / ENGINE.prefill_rps(2000.0, 0.5))
    assert p.n_decode == math.ceil(10.0 / ENGINE.decode_rps(200.0, 0.05))


def test_headroom_scales_the_forecast_rate_up():
    base = PointPolicy(ENGINE, TARGETS, headroom=1.0).provision(
        Forecast(rate=10.0, isl=2000.0, osl=200.0))
    padded = PointPolicy(ENGINE, TARGETS, headroom=1.5).provision(
        Forecast(rate=10.0, isl=2000.0, osl=200.0))
    assert padded.n_prefill >= base.n_prefill
    assert padded.total_workers > base.total_workers


def test_zero_rate_still_provisions_the_minimum():
    pol = PointPolicy(ENGINE, TARGETS, min_workers=1)
    p = pol.provision(Forecast(rate=0.0, isl=2000.0, osl=200.0))
    assert p.n_prefill == 1 and p.n_decode == 1


def test_infeasible_isl_raises_rather_than_silently_underprovisioning():
    pol = PointPolicy(ENGINE, TARGETS)
    with pytest.raises(ValueError, match="cannot meet"):
        pol.provision(Forecast(rate=1.0, isl=40000.0, osl=200.0))


def test_longer_outputs_need_more_decode_workers():
    pol = PointPolicy(ENGINE, TARGETS)
    short = pol.provision(Forecast(rate=10.0, isl=2000.0, osl=200.0))
    long = pol.provision(Forecast(rate=10.0, isl=2000.0, osl=800.0))
    assert long.n_decode > short.n_decode
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_policy.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.policy'`

- [ ] **Step 3: Write `planner_bench/policy.py`**

```python
"""Turn a forecast into prefill and decode worker counts.

This is Dynamo's SLA planner decision, reimplemented against our analytic engine
model: size each pool so that the predicted request rate fits inside the
per-engine rate that still meets the TTFT and ITL targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from planner_bench.engine import EngineProfile
from planner_bench.types import Forecast, Provision


@dataclass(frozen=True)
class SlaTargets:
    """Dynamo defaults: ttft_ms = 500.0, itl_ms = 50.0."""

    ttft_s: float = 0.5
    itl_s: float = 0.05


@dataclass(frozen=True)
class PointPolicy:
    """Provision for the point forecast. This is current Dynamo behaviour.

    ``headroom`` multiplies the forecast rate before sizing. Sweeping it is how
    the scoring stage equalises SLO violation rate across predictors so that
    GPU-hours can be compared fairly.
    """

    engine: EngineProfile
    targets: SlaTargets
    headroom: float = 1.0
    min_workers: int = 1

    def _size(self, rate: float, per_engine_rps: float, what: str) -> int:
        if per_engine_rps <= 0:
            raise ValueError(
                f"engine cannot meet the {what} target at this sequence length"
            )
        return max(self.min_workers, math.ceil(rate / per_engine_rps))

    def provision(self, forecast: Forecast) -> Provision:
        rate = max(0.0, forecast.rate) * self.headroom
        return Provision(
            n_prefill=self._size(
                rate, self.engine.prefill_rps(forecast.isl, self.targets.ttft_s), "TTFT"
            ),
            n_decode=self._size(
                rate, self.engine.decode_rps(forecast.osl, self.targets.itl_s), "ITL"
            ),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_policy.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add planner_bench/policy.py tests/test_policy.py
git commit -m "feat: point provisioning policy with sweepable headroom"
```

---

### Task 6: The analytic simulator

**Files:**
- Create: `planner_bench/sim.py`
- Test: `tests/test_sim.py`

**Interfaces:**
- Consumes: `EngineProfile`, `SlaTargets`, `Provision`, `IntervalResult`.
- Produces: `Simulator(engine: EngineProfile, targets: SlaTargets)` with `run_interval(index: int, provision: Provision, rate: float, isl: float, osl: float, interval_s: float) -> IntervalResult`.

The simulator receives the interval's true rate, ISL and OSL, and the capacity that was provisioned from a forecast made before that was known. Prefill latency is M/M/1 per engine with load split evenly; decode ITL comes from the batch size implied by Little's law at the actual arrival rate.

Violation is decided per interval and weighted by the requests in that interval. This is coarser than per-request accounting and it is a stated limitation in the README.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_sim.py`:

```python
import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, SlaTargets
from planner_bench.sim import Simulator
from planner_bench.types import Forecast, Provision

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(ttft_s=0.5, itl_s=0.05)
SIM = Simulator(ENGINE, TARGETS)


def test_gpu_seconds_is_workers_times_interval():
    r = SIM.run_interval(0, Provision(2, 3), rate=1.0, isl=2000, osl=200, interval_s=180.0)
    assert r.gpu_seconds == pytest.approx(5 * 180.0)


def test_requests_is_rate_times_interval():
    r = SIM.run_interval(0, Provision(2, 3), rate=4.0, isl=2000, osl=200, interval_s=180.0)
    assert r.requests == pytest.approx(720.0)


def test_exactly_right_provisioning_meets_both_slas():
    """Closed form: provision from the true load, then serve exactly that load."""
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0)
    prov = PointPolicy(ENGINE, TARGETS).provision(fc)
    r = SIM.run_interval(0, prov, rate=10.0, isl=2000.0, osl=200.0, interval_s=180.0)
    assert not r.ttft_violated
    assert not r.itl_violated


def test_severe_underprovisioning_violates_ttft():
    r = SIM.run_interval(0, Provision(1, 40), rate=50.0, isl=2000, osl=200, interval_s=180.0)
    assert r.ttft_violated


def test_severe_underprovisioning_violates_itl():
    r = SIM.run_interval(0, Provision(40, 1), rate=50.0, isl=2000, osl=200, interval_s=180.0)
    assert r.itl_violated


def test_overload_reports_finite_latency_rather_than_infinity():
    r = SIM.run_interval(0, Provision(1, 1), rate=1000.0, isl=2000, osl=200, interval_s=180.0)
    assert r.achieved_ttft_s == r.achieved_ttft_s        # not NaN
    assert r.achieved_ttft_s < float("inf")
    assert r.ttft_violated


def test_zero_load_meets_slas_and_reports_service_time():
    r = SIM.run_interval(0, Provision(1, 1), rate=0.0, isl=2000, osl=200, interval_s=180.0)
    assert not r.violated
    assert r.achieved_ttft_s == pytest.approx(ENGINE.prefill_service_time_s(2000))


def test_adding_workers_never_makes_latency_worse():
    small = SIM.run_interval(0, Provision(2, 2), rate=8.0, isl=2000, osl=200, interval_s=180.0)
    big = SIM.run_interval(0, Provision(8, 8), rate=8.0, isl=2000, osl=200, interval_s=180.0)
    assert big.achieved_ttft_s <= small.achieved_ttft_s
    assert big.achieved_itl_s <= small.achieved_itl_s
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_sim.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.sim'`

- [ ] **Step 3: Write `planner_bench/sim.py`**

```python
"""Analytic serving model.

Given the capacity that was provisioned and the load that actually arrived,
report achieved TTFT, achieved ITL and GPU-seconds burned. The simulator always
sees ground truth; predictors never do.

This is an approximation, not an engine simulator. Only relative comparisons
between predictors under the same model are meaningful. See the fidelity section
of the README.
"""

from __future__ import annotations

from dataclasses import dataclass

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.types import IntervalResult, Provision

# Utilisation is capped just below 1.0 so an overloaded interval reports a large
# finite latency instead of infinity. It is still counted as a violation.
_MAX_RHO = 0.999


@dataclass(frozen=True)
class Simulator:
    engine: EngineProfile
    targets: SlaTargets

    def _achieved_ttft(self, n_prefill: int, rate: float, isl: float) -> float:
        """M/M/1 per engine, arrivals split evenly across the prefill pool."""
        s = self.engine.prefill_service_time_s(isl)
        if n_prefill <= 0:
            return float(self.targets.ttft_s * 1e6)
        per_engine_rate = rate / n_prefill
        rho = min(per_engine_rate * s, _MAX_RHO)
        wait = rho * s / (1.0 - rho)
        return s + wait

    def _achieved_itl(self, n_decode: int, rate: float, osl: float) -> float:
        """Little's law inverted: the arrival rate implies a resident batch size."""
        if n_decode <= 0:
            return float(self.targets.itl_s * 1e6)
        # concurrency = rate * time_in_system; time_in_system = osl * iter_time.
        # Solve iteratively since iter_time depends on batch size.
        batch = 1.0
        for _ in range(50):
            iter_time = self.engine.iter_time_s(int(round(batch)))
            new_batch = (rate / n_decode) * osl * iter_time
            if abs(new_batch - batch) < 1e-9:
                batch = new_batch
                break
            batch = new_batch
            if batch > self.engine.max_batch_size * 1000:
                break   # diverging: the pool is far too small
        batch_i = max(1, int(round(batch)))
        return self.engine.iter_time_s(batch_i)

    def run_interval(
        self,
        index: int,
        provision: Provision,
        rate: float,
        isl: float,
        osl: float,
        interval_s: float,
    ) -> IntervalResult:
        ttft = self._achieved_ttft(provision.n_prefill, rate, isl)
        itl = self._achieved_itl(provision.n_decode, rate, osl)
        return IntervalResult(
            index=index,
            provision=provision,
            achieved_ttft_s=ttft,
            achieved_itl_s=itl,
            ttft_violated=ttft > self.targets.ttft_s,
            itl_violated=itl > self.targets.itl_s,
            requests=rate * interval_s,
            gpu_seconds=provision.total_workers * interval_s,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_sim.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add planner_bench/sim.py tests/test_sim.py
git commit -m "feat: analytic serving simulator with closed-form latency"
```

---

### Task 7: Scoring and the SLO-matched comparison

**Files:**
- Create: `planner_bench/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: `IntervalResult` from `planner_bench.types`.
- Produces: `RunMetrics` dataclass with fields `gpu_hours`, `slo_violation_rate`, `intervals_under`, `intervals_over`, `n_intervals`, `total_requests`; `summarise(results: list[IntervalResult], forecast_rates: list[float], actual_rates: list[float]) -> RunMetrics`; `mae(forecast: list[float], actual: list[float]) -> float`.

An interval counts as under-provisioned when it violated an SLA, and over-provisioned when it met both SLAs with more than double the workers the oracle would have needed. Only `gpu_hours` and `slo_violation_rate` are headline numbers; MAE is reported for contrast and is explicitly not the ranking metric.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_score.py`:

```python
import pytest
from planner_bench.score import RunMetrics, mae, summarise
from planner_bench.types import IntervalResult, Provision


def _result(idx, *, workers=2, violated=False, requests=100.0, interval_s=180.0):
    return IntervalResult(
        index=idx,
        provision=Provision(workers, workers),
        achieved_ttft_s=1.0 if violated else 0.1,
        achieved_itl_s=0.01,
        ttft_violated=violated,
        itl_violated=False,
        requests=requests,
        gpu_seconds=2 * workers * interval_s,
    )


def test_gpu_hours_sums_gpu_seconds_and_converts():
    m = summarise([_result(0), _result(1)], [1.0, 1.0], [1.0, 1.0])
    assert m.gpu_hours == pytest.approx((2 * 2 * 180.0 * 2) / 3600.0)


def test_slo_violation_rate_is_request_weighted():
    results = [
        _result(0, violated=True, requests=300.0),
        _result(1, violated=False, requests=100.0),
    ]
    m = summarise(results, [1.0, 1.0], [1.0, 1.0])
    assert m.slo_violation_rate == pytest.approx(0.75)


def test_zero_requests_gives_zero_violation_rate_not_a_division_error():
    m = summarise([_result(0, requests=0.0)], [0.0], [0.0])
    assert m.slo_violation_rate == 0.0


def test_intervals_under_counts_violations():
    results = [_result(0, violated=True), _result(1), _result(2, violated=True)]
    m = summarise(results, [1.0] * 3, [1.0] * 3)
    assert m.intervals_under == 2


def test_mae_is_the_mean_absolute_error():
    assert mae([1.0, 2.0, 3.0], [1.0, 4.0, 3.0]) == pytest.approx(2.0 / 3.0)


def test_mae_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        mae([1.0], [1.0, 2.0])


def test_summarise_rejects_empty_results():
    with pytest.raises(ValueError):
        summarise([], [], [])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_score.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.score'`

- [ ] **Step 3: Write `planner_bench/score.py`**

```python
"""Aggregate per-interval results into the numbers the benchmark reports.

GPU-hours and SLO violation rate are the headline pair, reported separately and
never combined into a single score. They trade off against each other, and
collapsing them would hide the entire point of the benchmark.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from planner_bench.types import IntervalResult

# An interval counts as over-provisioned when it met both SLAs with more than
# this multiple of the workers actually needed to meet them.
_OVER_PROVISION_FACTOR = 2.0


@dataclass(frozen=True)
class RunMetrics:
    gpu_hours: float
    slo_violation_rate: float
    intervals_under: int
    intervals_over: int
    n_intervals: int
    total_requests: float
    forecast_mae: float

    def to_dict(self) -> dict:
        return asdict(self)


def mae(forecast: list[float], actual: list[float]) -> float:
    """Mean absolute error. Reported for contrast, never used for ranking."""
    if len(forecast) != len(actual):
        raise ValueError("forecast and actual must be the same length")
    if not forecast:
        return 0.0
    return sum(abs(f - a) for f, a in zip(forecast, actual)) / len(forecast)


def summarise(
    results: list[IntervalResult],
    forecast_rates: list[float],
    actual_rates: list[float],
) -> RunMetrics:
    if not results:
        raise ValueError("cannot summarise an empty run")

    gpu_seconds = sum(r.gpu_seconds for r in results)
    total_requests = sum(r.requests for r in results)
    violated_requests = sum(r.requests for r in results if r.violated)

    met = [r for r in results if not r.violated]
    median_workers = (
        sorted(r.provision.total_workers for r in met)[len(met) // 2] if met else 0
    )
    intervals_over = sum(
        1
        for r in met
        if median_workers > 0
        and r.provision.total_workers > _OVER_PROVISION_FACTOR * median_workers
    )

    return RunMetrics(
        gpu_hours=gpu_seconds / 3600.0,
        slo_violation_rate=(violated_requests / total_requests) if total_requests else 0.0,
        intervals_under=sum(1 for r in results if r.violated),
        intervals_over=intervals_over,
        n_intervals=len(results),
        total_requests=total_requests,
        forecast_mae=mae(forecast_rates, actual_rates),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_score.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add planner_bench/score.py tests/test_score.py
git commit -m "feat: run metrics with request-weighted SLO violation rate"
```

---

### Task 8: The runner, the oracle-dominance invariant, and determinism

This is the task that makes the benchmark real: it wires predictor, policy, simulator and scoring into one loop and asserts the invariant that catches a broken harness.

**Files:**
- Create: `planner_bench/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `RunConfig` dataclass (`predictor: str`, `engine: EngineProfile`, `targets: SlaTargets`, `headroom: float = 1.0`, `warmup: int = 5`), and `run(series: IntervalSeries, config: RunConfig) -> RunMetrics`, plus `sweep_headroom(series, config, target_violation_rate, grid) -> tuple[float, RunMetrics]`.

The loop, for interval `i`:
1. Feed the predictor the actuals for interval `i - 1`.
2. Ask it to predict interval `i`.
3. Provision from that prediction.
4. Simulate interval `i` against its true rate, ISL and OSL.

Intervals before `warmup` are simulated but excluded from the metrics, so every predictor is scored over the same window regardless of how much history it needs.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_runner.py`:

```python
import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.runner import RunConfig, run, sweep_headroom
from planner_bench.traces.synthetic import step_burst

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)
SERIES = step_burst(n_intervals=40)


def _cfg(name, headroom=1.0):
    return RunConfig(predictor=name, engine=ENGINE, targets=TARGETS, headroom=headroom)


def test_run_scores_only_the_post_warmup_intervals():
    m = run(SERIES, _cfg("constant"))
    assert m.n_intervals == len(SERIES) - 5


def test_run_is_deterministic():
    assert run(SERIES, _cfg("constant")).to_dict() == run(SERIES, _cfg("constant")).to_dict()


def test_oracle_weakly_dominates_constant_on_a_burst():
    """The invariant that catches a broken harness.

    Perfect foresight cannot be worse than last-value on both axes at once.
    """
    oracle = run(SERIES, _cfg("oracle"))
    constant = run(SERIES, _cfg("constant"))
    assert oracle.slo_violation_rate <= constant.slo_violation_rate + 1e-9


def test_constant_misses_the_burst_onset():
    """A last-value predictor must under-provision the interval a burst starts."""
    assert run(SERIES, _cfg("constant")).intervals_under >= 1


def test_oracle_never_violates_on_a_step_burst():
    assert run(SERIES, _cfg("oracle")).slo_violation_rate == pytest.approx(0.0)


def test_more_headroom_trades_gpu_hours_for_fewer_violations():
    lean = run(SERIES, _cfg("constant", headroom=1.0))
    padded = run(SERIES, _cfg("constant", headroom=3.0))
    assert padded.gpu_hours > lean.gpu_hours
    assert padded.slo_violation_rate <= lean.slo_violation_rate


def test_sweep_headroom_finds_the_cheapest_setting_meeting_the_target():
    headroom, metrics = sweep_headroom(
        SERIES, _cfg("constant"), target_violation_rate=0.01,
        grid=[1.0, 1.5, 2.0, 3.0, 5.0],
    )
    assert metrics.slo_violation_rate <= 0.01
    assert headroom in (1.0, 1.5, 2.0, 3.0, 5.0)


def test_sweep_returns_the_largest_grid_point_when_the_target_is_unreachable():
    headroom, _ = sweep_headroom(
        SERIES, _cfg("constant"), target_violation_rate=-1.0, grid=[1.0, 2.0],
    )
    assert headroom == 2.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.runner'`

- [ ] **Step 3: Write `planner_bench/runner.py`**

```python
"""The interval loop that wires predictor, policy, simulator and scoring together.

For each interval i: feed the predictor interval i-1's actuals, ask for a
prediction of interval i, provision from that prediction, then simulate interval
i against its true load. The predictor never sees interval i before predicting it.
"""

from __future__ import annotations

from dataclasses import dataclass

from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, SlaTargets
from planner_bench.predictors import get_predictor
from planner_bench.predictors.simple import OraclePredictor
from planner_bench.score import RunMetrics, summarise
from planner_bench.sim import Simulator
from planner_bench.types import Forecast, IntervalSeries


@dataclass(frozen=True)
class RunConfig:
    predictor: str
    engine: EngineProfile
    targets: SlaTargets
    headroom: float = 1.0
    warmup: int = 5


def run(series: IntervalSeries, config: RunConfig) -> RunMetrics:
    """Score one predictor on one workload."""
    rate_p = get_predictor(config.predictor)()
    isl_p = get_predictor(config.predictor)()
    osl_p = get_predictor(config.predictor)()

    # The oracle is the one predictor that is handed the future on purpose.
    for pred, values in (
        (rate_p, series.request_rate), (isl_p, series.isl), (osl_p, series.osl)
    ):
        if isinstance(pred, OraclePredictor):
            pred.set_future(list(values))

    policy = PointPolicy(config.engine, config.targets, headroom=config.headroom)
    sim = Simulator(config.engine, config.targets)

    results, forecast_rates, actual_rates = [], [], []
    for i in range(len(series)):
        if i > 0:
            rate_p.add_data_point(series.request_rate[i - 1])
            isl_p.add_data_point(series.isl[i - 1])
            osl_p.add_data_point(series.osl[i - 1])

        forecast = Forecast(
            rate=rate_p.predict_next() if i > 0 else series.request_rate[0],
            isl=isl_p.predict_next() if i > 0 else series.isl[0],
            osl=osl_p.predict_next() if i > 0 else series.osl[0],
        )
        # A predictor that has seen nothing yet can return 0 for isl or osl, which
        # is not a meaningful sequence length. Fall back to the first observation.
        forecast = Forecast(
            rate=forecast.rate,
            isl=forecast.isl if forecast.isl > 0 else series.isl[0],
            osl=forecast.osl if forecast.osl > 0 else series.osl[0],
        )

        result = sim.run_interval(
            index=i,
            provision=policy.provision(forecast),
            rate=series.request_rate[i],
            isl=series.isl[i],
            osl=series.osl[i],
            interval_s=series.interval_s,
        )
        if i >= config.warmup:
            results.append(result)
            forecast_rates.append(forecast.rate)
            actual_rates.append(series.request_rate[i])

    return summarise(results, forecast_rates, actual_rates)


def sweep_headroom(
    series: IntervalSeries,
    config: RunConfig,
    target_violation_rate: float,
    grid: list[float],
) -> tuple[float, RunMetrics]:
    """Find the cheapest headroom whose violation rate meets the target.

    This is how GPU-hours are compared fairly: every predictor is first tuned to
    the same SLO violation rate, then their GPU-hours are compared. Comparing
    cost at unmatched SLO is meaningless.
    """
    best: tuple[float, RunMetrics] | None = None
    for h in sorted(grid):
        metrics = run(series, RunConfig(
            predictor=config.predictor, engine=config.engine, targets=config.targets,
            headroom=h, warmup=config.warmup,
        ))
        if metrics.slo_violation_rate <= target_violation_rate:
            return h, metrics
        best = (h, metrics)
    assert best is not None, "grid must not be empty"
    return best
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_runner.py -v`
Expected: 8 passed

- [ ] **Step 5: Run the whole suite**

Run: `uv run pytest -v`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add planner_bench/runner.py tests/test_runner.py
git commit -m "feat: interval runner, headroom sweep and oracle-dominance invariant"
```

---

### Task 9: CLI and the scoreboard

**Files:**
- Create: `planner_bench/cli.py`, `planner_bench/report.py`
- Test: `tests/test_report.py`, `tests/golden/scoreboard_synthetic.json`

**Interfaces:**
- Consumes: `RunMetrics`, `run`, `sweep_headroom`.
- Produces: `build_scoreboard(series, predictors, engine, targets, target_violation_rate, grid) -> dict`, `render_markdown(scoreboard: dict) -> str`, and `main(argv: list[str] | None = None) -> int`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_report.py`:

```python
import json
from pathlib import Path

import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.report import build_scoreboard, render_markdown
from planner_bench.traces.synthetic import step_burst

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)
GOLDEN = Path("tests/golden/scoreboard_synthetic.json")


def _board():
    return build_scoreboard(
        series=step_burst(n_intervals=40),
        predictors=["constant", "oracle"],
        engine=ENGINE, targets=TARGETS,
        target_violation_rate=0.01, grid=[1.0, 1.5, 2.0, 3.0],
    )


def test_scoreboard_has_an_entry_per_predictor():
    board = _board()
    assert set(board["results"]) == {"constant", "oracle"}


def test_scoreboard_records_the_workload_name():
    assert _board()["workload"] == "synthetic-step-burst"


def test_scoreboard_is_deterministic():
    assert _board() == _board()


def test_scoreboard_matches_the_golden_file():
    if not GOLDEN.exists():
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(_board(), indent=2, sort_keys=True))
        pytest.skip("golden file created; re-run to compare")
    assert _board() == json.loads(GOLDEN.read_text())


def test_markdown_mentions_every_predictor_and_has_no_em_dashes():
    md = render_markdown(_board())
    assert "constant" in md and "oracle" in md
    assert "—" not in md
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.report'`

- [ ] **Step 3: Write `planner_bench/report.py`**

```python
"""Build and render the scoreboard.

Every predictor is first tuned to the same SLO violation rate via a headroom
sweep, then compared on GPU-hours. Comparing cost at unmatched SLO would be
meaningless, so the matched violation rate is reported alongside every row.
"""

from __future__ import annotations

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.runner import RunConfig, sweep_headroom
from planner_bench.types import IntervalSeries


def build_scoreboard(
    series: IntervalSeries,
    predictors: list[str],
    engine: EngineProfile,
    targets: SlaTargets,
    target_violation_rate: float,
    grid: list[float],
) -> dict:
    results = {}
    for name in predictors:
        headroom, metrics = sweep_headroom(
            series,
            RunConfig(predictor=name, engine=engine, targets=targets),
            target_violation_rate=target_violation_rate,
            grid=grid,
        )
        results[name] = {"headroom": headroom, **metrics.to_dict()}

    return {
        "workload": series.name,
        "interval_s": series.interval_s,
        "n_intervals_total": len(series),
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
        "| predictor | GPU-hours | violation rate | headroom | intervals under | forecast MAE |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        lines.append(
            f"| `{name}` | {r['gpu_hours']:.2f} | {r['slo_violation_rate']:.2%} | "
            f"{r['headroom']:.2f} | {r['intervals_under']} | {r['forecast_mae']:.3f} |"
        )
    lines += [
        "",
        "Lower GPU-hours is better, at equal violation rate. Forecast MAE is shown "
        "for contrast and is not the ranking metric.",
    ]
    return "\n".join(lines)
```

- [ ] **Step 4: Write `planner_bench/cli.py`**

```python
"""Command line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.predictors import available
from planner_bench.report import build_scoreboard, render_markdown
from planner_bench.traces.synthetic import step_burst

# Placeholder engine numbers. Replaced with calibrated values in Task 12; the
# README states the source. Only relative comparisons are meaningful either way.
DEFAULT_ENGINE = EngineProfile(
    prefill_tokens_per_s=20000.0,
    decode_iter_s_at_batch1=0.010,
    batch_slowdown_alpha=0.02,
    max_batch_size=256,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="planner-bench")
    ap.add_argument("--workload", default="synthetic", help="synthetic or a BurstGPT csv path")
    ap.add_argument("--predictors", nargs="+", default=["constant", "arima", "oracle"])
    ap.add_argument("--target-violation-rate", type=float, default=0.01)
    ap.add_argument("--grid", nargs="+", type=float, default=[1.0, 1.25, 1.5, 2.0, 3.0, 5.0])
    ap.add_argument("--out", type=Path, default=Path("scoreboard"))
    ap.add_argument("--list-predictors", action="store_true")
    args = ap.parse_args(argv)

    if args.list_predictors:
        print("\n".join(available()))
        return 0

    if args.workload == "synthetic":
        series = step_burst()
    else:
        from planner_bench.traces.burstgpt import load_burstgpt

        series = load_burstgpt(Path(args.workload), interval_s=180.0)

    board = build_scoreboard(
        series=series,
        predictors=args.predictors,
        engine=DEFAULT_ENGINE,
        targets=SlaTargets(),
        target_violation_rate=args.target_violation_rate,
        grid=args.grid,
    )
    args.out.with_suffix(".json").write_text(json.dumps(board, indent=2, sort_keys=True))
    md = render_markdown(board)
    args.out.with_suffix(".md").write_text(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run tests, generating the golden file on the first pass**

Run: `uv run pytest tests/test_report.py -v`
Expected: first run creates the golden file and skips one test. Run again.

Run: `uv run pytest tests/test_report.py -v`
Expected: 5 passed

- [ ] **Step 6: Run the CLI end to end**

Run: `uv run planner-bench --workload synthetic --predictors constant oracle --out /tmp/sb`
Expected: a markdown table on stdout with `oracle` at or below `constant` on GPU-hours.

- [ ] **Step 7: Commit**

```bash
git add planner_bench/report.py planner_bench/cli.py tests/test_report.py tests/golden
git commit -m "feat: scoreboard builder, markdown renderer and CLI"
```

---

### Task 10: BurstGPT loader

**Files:**
- Create: `planner_bench/traces/burstgpt.py`
- Modify: `planner_bench/traces/__init__.py` (export `load_burstgpt`)
- Test: `tests/test_burstgpt.py`, `tests/fixtures/burstgpt_sample.csv`

**Interfaces:**
- Consumes: `IntervalSeries`.
- Produces: `load_burstgpt(path: Path, interval_s: float = 180.0, model: str | None = None, log_type: str | None = None) -> IntervalSeries`.

BurstGPT columns: `Timestamp` (seconds from the start of day 0), `Session ID`, `Elapsed time`, `Model` (`ChatGPT` or `GPT-4`), `Request tokens`, `Response tokens`, `Total tokens`, `Log Type` (`Conversation log` or `API log`). `Request tokens` is ISL, `Response tokens` is OSL, and binned `Timestamp` counts give the request rate.

Filtering by `model` and `log_type` is what produces the several distinct workloads the spec requires be reported separately rather than pooled.

- [ ] **Step 1: Create the fixture**

Create `tests/fixtures/burstgpt_sample.csv`. Interval 0 covers t in [0, 180): 3 requests. Interval 1 covers [180, 360): 1 request. Interval 2 is empty. Interval 3 covers [540, 720): 2 requests.

```csv
Timestamp,Session ID,Elapsed time,Model,Request tokens,Response tokens,Total tokens,Log Type
10,s1,1.0,ChatGPT,100,50,150,Conversation log
20,s1,1.0,ChatGPT,300,150,450,Conversation log
30,s2,1.0,GPT-4,200,100,300,API log
200,s3,1.0,ChatGPT,400,200,600,API log
600,s4,1.0,ChatGPT,100,100,200,Conversation log
700,s5,1.0,GPT-4,500,300,800,API log
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_burstgpt.py`:

```python
from pathlib import Path

import pytest
from planner_bench.traces.burstgpt import load_burstgpt

FIXTURE = Path("tests/fixtures/burstgpt_sample.csv")


def test_bins_cover_the_whole_trace_including_empty_intervals():
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert len(ts) == 4          # t=10..700 spans four 180s bins


def test_request_rate_is_count_over_interval_length():
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert ts.request_rate[0] == pytest.approx(3 / 180.0)
    assert ts.request_rate[1] == pytest.approx(1 / 180.0)
    assert ts.request_rate[2] == 0.0


def test_isl_and_osl_are_interval_means():
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert ts.isl[0] == pytest.approx((100 + 300 + 200) / 3)
    assert ts.osl[0] == pytest.approx((50 + 150 + 100) / 3)


def test_empty_intervals_carry_the_last_seen_sequence_lengths():
    """A zero-traffic interval has no mean, so the previous one is carried forward
    rather than producing a zero that would make the policy provision nonsense."""
    ts = load_burstgpt(FIXTURE, interval_s=180.0)
    assert ts.isl[2] == ts.isl[1]
    assert ts.osl[2] == ts.osl[1]


def test_filtering_by_model_selects_a_distinct_workload():
    ts = load_burstgpt(FIXTURE, interval_s=180.0, model="GPT-4")
    assert ts.isl[0] == pytest.approx(200.0)
    assert "GPT-4" in ts.name


def test_filtering_by_log_type_selects_a_distinct_workload():
    ts = load_burstgpt(FIXTURE, interval_s=180.0, log_type="API log")
    assert ts.request_rate[0] == pytest.approx(1 / 180.0)


def test_filtering_everything_out_raises_rather_than_returning_empty():
    with pytest.raises(ValueError, match="no rows"):
        load_burstgpt(FIXTURE, interval_s=180.0, model="Nonexistent")


def test_missing_file_raises_with_a_download_hint():
    with pytest.raises(FileNotFoundError, match="HPMLL/BurstGPT"):
        load_burstgpt(Path("/nonexistent/BurstGPT_1.csv"))
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_burstgpt.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.traces.burstgpt'`

- [ ] **Step 4: Write `planner_bench/traces/burstgpt.py`**

```python
"""Loader for the BurstGPT trace (CC-BY-4.0, github.com/HPMLL/BurstGPT).

Columns: Timestamp (seconds from the start of day 0), Session ID, Elapsed time,
Model, Request tokens, Response tokens, Total tokens, Log Type.

Request tokens is the input sequence length, Response tokens the output sequence
length, and binned Timestamp counts give the request rate.

Filtering by Model and Log Type yields several workloads with different
burstiness. They are always reported separately; pooling them would average away
the behaviour this benchmark exists to measure.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from planner_bench.types import IntervalSeries

_DOWNLOAD_HINT = (
    "BurstGPT trace not found. Download BurstGPT_1.csv from "
    "https://github.com/HPMLL/BurstGPT (CC-BY-4.0) into data/cache/."
)


def load_burstgpt(
    path: Path,
    interval_s: float = 180.0,
    model: str | None = None,
    log_type: str | None = None,
) -> IntervalSeries:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(_DOWNLOAD_HINT)

    df = pd.read_csv(path)
    name_parts = [path.stem]
    if model is not None:
        df = df[df["Model"] == model]
        name_parts.append(model)
    if log_type is not None:
        df = df[df["Log Type"] == log_type]
        name_parts.append(log_type.replace(" ", "-"))
    if df.empty:
        raise ValueError(f"no rows left after filtering {path.name}")

    df = df.assign(_bin=(df["Timestamp"] // interval_s).astype(int))
    n_bins = int(df["_bin"].max()) + 1

    counts = df.groupby("_bin").size()
    isl_mean = df.groupby("_bin")["Request tokens"].mean()
    osl_mean = df.groupby("_bin")["Response tokens"].mean()

    rate, isl, osl = [], [], []
    last_isl, last_osl = float(isl_mean.iloc[0]), float(osl_mean.iloc[0])
    for b in range(n_bins):
        n = int(counts.get(b, 0))
        rate.append(n / interval_s)
        if n > 0:
            last_isl = float(isl_mean[b])
            last_osl = float(osl_mean[b])
        # An empty interval has no mean sequence length. Carrying the previous
        # value forward keeps the policy from sizing against a zero.
        isl.append(last_isl)
        osl.append(last_osl)

    return IntervalSeries(
        name="/".join(name_parts),
        interval_s=interval_s,
        request_rate=rate,
        isl=isl,
        osl=osl,
    )
```

- [ ] **Step 5: Export it**

In `planner_bench/traces/__init__.py`:

```python
from planner_bench.traces.burstgpt import load_burstgpt
from planner_bench.traces.synthetic import step_burst

__all__ = ["load_burstgpt", "step_burst"]
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/test_burstgpt.py -v`
Expected: 8 passed

- [ ] **Step 7: Commit**

```bash
git add planner_bench/traces tests/test_burstgpt.py tests/fixtures
git commit -m "feat: BurstGPT trace loader with per-workload filtering"
```

---

### Task 11: TimesFM and Chronos predictors, and H1

**Files:**
- Create: `planner_bench/predictors/tsfm.py`
- Modify: `planner_bench/predictors/registry.py`
- Test: `tests/test_tsfm_predictors.py`

**Interfaces:**
- Consumes: `BasePredictor`.
- Produces: `TimesFMPredictor(context: int = 512)` and `ChronosPredictor(context: int = 512)`, both with `predict_next() -> float` and `predict_quantiles(levels: list[float]) -> dict[float, float]`. Registered as `"timesfm"` and `"chronos"`.

Both hold a lazily constructed module-level singleton, because loading 1.3GB of weights per predictor instance would make a sweep unusable. Three predictor instances per run times seven headroom settings times several workloads is a lot of loads to avoid.

`predict_quantiles` is the method Task 12 needs. It exists here because both models produce quantiles natively and it would be wasteful to run them twice.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_tsfm_predictors.py`:

```python
import pytest

timesfm = pytest.importorskip("timesfm3")

from planner_bench.predictors.tsfm import TimesFMPredictor  # noqa: E402


def test_falls_back_to_last_value_before_minimum_data_points():
    p = TimesFMPredictor()
    p.add_data_point(4.0)
    assert p.predict_next() == 4.0


def test_predicts_a_finite_non_negative_value():
    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    out = p.predict_next()
    assert out == out and out < float("inf") and out >= 0.0


def test_tracks_a_constant_series():
    p = TimesFMPredictor()
    for _ in range(60):
        p.add_data_point(5.0)
    assert p.predict_next() == pytest.approx(5.0, rel=0.3)


def test_quantiles_are_ordered_and_bracket_the_median():
    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    q = p.predict_quantiles([0.1, 0.5, 0.9])
    assert q[0.1] <= q[0.5] <= q[0.9]


def test_quantiles_fall_back_to_the_point_forecast_when_cold():
    p = TimesFMPredictor()
    p.add_data_point(4.0)
    q = p.predict_quantiles([0.1, 0.5, 0.9])
    assert q[0.1] == q[0.5] == q[0.9] == 4.0


def test_the_model_is_loaded_once_across_instances():
    from planner_bench.predictors import tsfm

    tsfm._FORECASTER = None
    a, b = TimesFMPredictor(), TimesFMPredictor()
    for v in range(1, 60):
        a.add_data_point(float(v))
        b.add_data_point(float(v))
    a.predict_next()
    first = tsfm._FORECASTER
    b.predict_next()
    assert tsfm._FORECASTER is first
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tsfm_predictors.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.predictors.tsfm'`

- [ ] **Step 3: Write `planner_bench/predictors/tsfm.py`**

```python
"""Time-series foundation model predictors behind Dynamo's predictor interface.

TimesFM 3.0 weights are released under timesfm-non-commercial-license-v1.0 and
are restricted to non-commercial, non-production use. Chronos weights are
Apache-2.0 and are included so the same question has a commercially usable
answer.

The model is a module-level singleton. A headroom sweep instantiates predictors
many times over, and loading 1.3GB of weights per instance would make the
benchmark unusable.
"""

from __future__ import annotations

import logging

import numpy as np

from planner_bench.predictors.vendored_base import BasePredictor

logger = logging.getLogger(__name__)

_FORECASTER = None
_CHRONOS = None
_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _forecaster():
    """Load TimesFM 3.0 once, on CPU. This machine has no CUDA device."""
    global _FORECASTER
    if _FORECASTER is None:
        from timesfm3 import ModelConfig, TimesFM3Forecaster

        _FORECASTER = TimesFM3Forecaster(
            ModelConfig(device="cpu", per_core_batch_size=8, quantiles=_QUANTILE_LEVELS)
        )
    return _FORECASTER


class TimesFMPredictor(BasePredictor):
    """Zero-shot TimesFM 3.0, one step ahead."""

    def __init__(self, minimum_data_points: int = 8, context: int = 512) -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self.context = context

    def _forecast(self) -> tuple[float, dict[float, float]] | None:
        if len(self.data_buffer) < self.minimum_data_points:
            return None
        ctx = np.asarray(self.data_buffer[-self.context:], dtype=np.float32)
        try:
            out = _forecaster().predict(
                context=ctx.reshape(1, -1), horizon=1,
                return_quantiles=True, make_positive=True,
            )
        except Exception:
            logger.debug("timesfm failed, falling back to last value", exc_info=True)
            return None
        point = float(np.atleast_2d(out.forecast)[0][0])
        quantiles: dict[float, float] = {}
        if out.quantiles is not None:
            q = np.asarray(out.quantiles)
            q = q[0] if q.ndim == 3 else q          # (horizon, n_quantiles)
            quantiles = {lvl: float(q[0, i]) for i, lvl in enumerate(_QUANTILE_LEVELS)}
        return point, quantiles

    def predict_next(self) -> float:
        got = self._forecast()
        if got is None:
            return self.get_last_value()
        point, _ = got
        return max(0.0, point) if np.isfinite(point) else self.get_last_value()

    def predict_quantiles(self, levels: list[float]) -> dict[float, float]:
        """Optional extension to Dynamo's interface. This is what H2 tests."""
        got = self._forecast()
        if got is None or not got[1]:
            last = self.get_last_value()
            return {lvl: last for lvl in levels}
        _, quantiles = got
        return {lvl: max(0.0, _nearest(quantiles, lvl)) for lvl in levels}


class ChronosPredictor(BasePredictor):
    """Amazon Chronos, Apache-2.0 weights. Same interface as TimesFMPredictor."""

    def __init__(self, minimum_data_points: int = 8, context: int = 512,
                 model_name: str = "amazon/chronos-bolt-small") -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self.context = context
        self.model_name = model_name

    def _pipeline(self):
        global _CHRONOS
        if _CHRONOS is None:
            import torch
            from chronos import BaseChronosPipeline

            _CHRONOS = BaseChronosPipeline.from_pretrained(
                self.model_name, device_map="cpu", torch_dtype=torch.float32
            )
        return _CHRONOS

    def _quantiles(self) -> dict[float, float] | None:
        if len(self.data_buffer) < self.minimum_data_points:
            return None
        import torch

        ctx = torch.tensor(self.data_buffer[-self.context:], dtype=torch.float32)
        try:
            q, _ = self._pipeline().predict_quantiles(
                context=ctx, prediction_length=1, quantile_levels=_QUANTILE_LEVELS
            )
        except Exception:
            logger.debug("chronos failed, falling back to last value", exc_info=True)
            return None
        arr = q[0, 0].tolist()
        return {lvl: float(v) for lvl, v in zip(_QUANTILE_LEVELS, arr)}

    def predict_next(self) -> float:
        q = self._quantiles()
        if q is None:
            return self.get_last_value()
        return max(0.0, q[0.5])

    def predict_quantiles(self, levels: list[float]) -> dict[float, float]:
        q = self._quantiles()
        if q is None:
            last = self.get_last_value()
            return {lvl: last for lvl in levels}
        return {lvl: max(0.0, _nearest(q, lvl)) for lvl in levels}


def _nearest(quantiles: dict[float, float], level: float) -> float:
    """Pick the produced quantile closest to the requested level."""
    return quantiles[min(quantiles, key=lambda k: abs(k - level))]
```

- [ ] **Step 4: Register them**

In `planner_bench/predictors/registry.py`, add to `_BUILTIN`:

```python
    "timesfm": "planner_bench.predictors.tsfm:TimesFMPredictor",
    "chronos": "planner_bench.predictors.tsfm:ChronosPredictor",
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_tsfm_predictors.py -v`
Expected: 6 passed. First run downloads weights if the HF cache is cold.

- [ ] **Step 6: Produce the H1 result**

Run:

```bash
uv run planner-bench --workload data/cache/BurstGPT_1.csv \
  --predictors constant arima kalman prophet timesfm chronos oracle \
  --out results/h1_burstgpt
```

Record the table. H1 holds if `timesfm` uses fewer GPU-hours than `arima` at the matched violation rate.

- [ ] **Step 7: Commit**

```bash
git add planner_bench/predictors tests/test_tsfm_predictors.py results/
git commit -m "feat: TimesFM and Chronos predictors, H1 result on BurstGPT"
```

---

### Task 12: Quantile policy and H2

The headline hypothesis. Provisioning to a forecast quantile instead of a point estimate.

**Files:**
- Modify: `planner_bench/policy.py` (add `QuantilePolicy`), `planner_bench/runner.py` (accept a policy choice), `planner_bench/report.py` (report the policy per row)
- Test: `tests/test_quantile_policy.py`

**Interfaces:**
- Consumes: `Forecast.rate_quantiles`, `predict_quantiles` from `tsfm.py`.
- Produces: `QuantilePolicy(engine, targets, level: float = 0.9, headroom: float = 1.0, min_workers: int = 1)` with `provision(forecast: Forecast) -> Provision`; `RunConfig` gains `policy: str = "point"` and `quantile_level: float = 0.9`.

`QuantilePolicy` sizes from `forecast.rate_quantiles[level]` when present, and falls back to `forecast.rate` when the predictor cannot express uncertainty. That fallback is the honest comparison: a predictor with no quantiles is simply the point policy, which is exactly the status quo being argued against.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_quantile_policy.py`:

```python
import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, QuantilePolicy, SlaTargets
from planner_bench.types import Forecast

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)


def test_provisions_from_the_requested_quantile():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0,
                  rate_quantiles={0.5: 10.0, 0.9: 30.0})
    q = QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
    p = PointPolicy(ENGINE, TARGETS).provision(Forecast(30.0, 2000.0, 200.0))
    assert q == p


def test_falls_back_to_the_point_forecast_without_quantiles():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0, rate_quantiles=None)
    assert (QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
            == PointPolicy(ENGINE, TARGETS).provision(fc))


def test_uses_the_nearest_available_quantile():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0,
                  rate_quantiles={0.5: 10.0, 0.8: 25.0})
    q = QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
    assert q == PointPolicy(ENGINE, TARGETS).provision(Forecast(25.0, 2000.0, 200.0))


def test_a_higher_quantile_never_provisions_fewer_workers():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0,
                  rate_quantiles={0.5: 10.0, 0.9: 30.0})
    low = QuantilePolicy(ENGINE, TARGETS, level=0.5).provision(fc)
    high = QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
    assert high.total_workers >= low.total_workers


def test_headroom_still_applies_on_top_of_the_quantile():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0, rate_quantiles={0.9: 30.0})
    lean = QuantilePolicy(ENGINE, TARGETS, level=0.9, headroom=1.0).provision(fc)
    padded = QuantilePolicy(ENGINE, TARGETS, level=0.9, headroom=2.0).provision(fc)
    assert padded.total_workers > lean.total_workers
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_quantile_policy.py -v`
Expected: FAIL with `ImportError: cannot import name 'QuantilePolicy'`

- [ ] **Step 3: Add `QuantilePolicy` to `planner_bench/policy.py`**

```python
@dataclass(frozen=True)
class QuantilePolicy:
    """Provision for a forecast quantile rather than a point estimate.

    This is the H2 treatment. Dynamo's ``predict_next() -> float`` cannot express
    uncertainty, so a predictor without quantiles degrades to the point policy,
    which is precisely the status quo this is being compared against.
    """

    engine: EngineProfile
    targets: SlaTargets
    level: float = 0.9
    headroom: float = 1.0
    min_workers: int = 1

    def provision(self, forecast: Forecast) -> Provision:
        q = forecast.rate_quantiles
        if q:
            nearest = min(q, key=lambda k: abs(k - self.level))
            rate = q[nearest]
        else:
            rate = forecast.rate
        point = PointPolicy(
            self.engine, self.targets, headroom=self.headroom, min_workers=self.min_workers
        )
        return point.provision(
            Forecast(rate=rate, isl=forecast.isl, osl=forecast.osl)
        )
```

- [ ] **Step 4: Wire the policy choice into `runner.py`**

Add to `RunConfig`:

```python
    policy: str = "point"          # "point" or "quantile"
    quantile_level: float = 0.9
```

In `run`, replace the policy construction:

```python
    if config.policy == "quantile":
        policy = QuantilePolicy(
            config.engine, config.targets,
            level=config.quantile_level, headroom=config.headroom,
        )
    else:
        policy = PointPolicy(config.engine, config.targets, headroom=config.headroom)
```

And populate quantiles in the forecast, right after the point forecast is built:

```python
        rate_quantiles = None
        if config.policy == "quantile" and hasattr(rate_p, "predict_quantiles") and i > 0:
            rate_quantiles = rate_p.predict_quantiles([0.5, 0.9])
        forecast = Forecast(
            rate=forecast.rate, isl=forecast.isl, osl=forecast.osl,
            rate_quantiles=rate_quantiles,
        )
```

Add the imports: `from planner_bench.policy import PointPolicy, QuantilePolicy, SlaTargets`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_quantile_policy.py tests/test_runner.py -v`
Expected: all pass. The existing runner tests must still pass, since `policy` defaults to `"point"`.

- [ ] **Step 6: Produce the H2 result**

Run:

```bash
uv run planner-bench --workload data/cache/BurstGPT_1.csv \
  --predictors timesfm chronos --policy quantile --quantile-level 0.9 \
  --out results/h2_burstgpt_quantile
```

Compare against `results/h1_burstgpt`. H2 holds if the quantile policy uses fewer GPU-hours at the matched violation rate than every point predictor including `arima`.

First add the arguments to `cli.py`. In `main`, after the existing `ap.add_argument` calls:

```python
    ap.add_argument("--policy", choices=["point", "quantile"], default="point")
    ap.add_argument("--quantile-level", type=float, default=0.9)
```

and pass them through to `build_scoreboard`:

```python
    board = build_scoreboard(
        series=series,
        predictors=args.predictors,
        engine=DEFAULT_ENGINE,
        targets=SlaTargets(),
        target_violation_rate=args.target_violation_rate,
        grid=args.grid,
        policy=args.policy,
        quantile_level=args.quantile_level,
    )
```

Then widen `build_scoreboard` in `report.py` to accept and forward them:

```python
def build_scoreboard(
    series: IntervalSeries,
    predictors: list[str],
    engine: EngineProfile,
    targets: SlaTargets,
    target_violation_rate: float,
    grid: list[float],
    policy: str = "point",
    quantile_level: float = 0.9,
) -> dict:
    results = {}
    for name in predictors:
        headroom, metrics = sweep_headroom(
            series,
            RunConfig(
                predictor=name, engine=engine, targets=targets,
                policy=policy, quantile_level=quantile_level,
            ),
            target_violation_rate=target_violation_rate,
            grid=grid,
        )
        results[name] = {"headroom": headroom, "policy": policy, **metrics.to_dict()}
```

and add `"policy": policy` to the returned dict alongside `"workload"`. `sweep_headroom`
must forward the two new fields when it rebuilds `RunConfig`:

```python
        metrics = run(series, RunConfig(
            predictor=config.predictor, engine=config.engine, targets=config.targets,
            headroom=h, warmup=config.warmup,
            policy=config.policy, quantile_level=config.quantile_level,
        ))
```

Regenerate the golden file after this change, since the scoreboard dict gains a key:
delete `tests/golden/scoreboard_synthetic.json`, run the tests twice, and inspect the
diff before committing it.

- [ ] **Step 7: Commit**

```bash
git add planner_bench tests/test_quantile_policy.py results/
git commit -m "feat: quantile provisioning policy, H2 result"
```

---

### Task 13: Multivariate predictor and H3

**Files:**
- Create: `planner_bench/predictors/multivariate.py`
- Modify: `planner_bench/runner.py` (a multivariate branch)
- Test: `tests/test_multivariate.py`

**Interfaces:**
- Consumes: TimesFM's `predict` with a multi-row context.
- Produces: `MultivariatePredictor` protocol with `add_observation(rate: float, isl: float, osl: float) -> None` and `predict_next() -> tuple[float, float, float]`; `TimesFMMultivariate(context: int = 512, minimum_data_points: int = 8)`.

This deliberately does not fit `BasePredictor`, because `BasePredictor` forecasts one scalar and Dynamo therefore runs three unrelated predictors over three correlated signals. That mismatch is itself part of the H3 finding, so the H3 comparison is reported in its own table rather than mixed into the H1 scoreboard.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_multivariate.py`:

```python
import pytest

pytest.importorskip("timesfm3")

from planner_bench.predictors.multivariate import TimesFMMultivariate  # noqa: E402


def test_returns_three_values():
    p = TimesFMMultivariate()
    for i in range(1, 60):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)
    out = p.predict_next()
    assert len(out) == 3


def test_all_three_are_finite_and_non_negative():
    p = TimesFMMultivariate()
    for i in range(1, 60):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)
    for v in p.predict_next():
        assert v == v and v < float("inf") and v >= 0.0


def test_falls_back_to_last_observation_when_cold():
    p = TimesFMMultivariate()
    p.add_observation(rate=4.0, isl=2000.0, osl=200.0)
    assert p.predict_next() == (4.0, 2000.0, 200.0)


def test_falls_back_before_any_observation():
    assert TimesFMMultivariate().predict_next() == (0.0, 0.0, 0.0)


def test_tracks_constant_series_on_all_three_channels():
    p = TimesFMMultivariate()
    for _ in range(60):
        p.add_observation(rate=5.0, isl=2000.0, osl=200.0)
    rate, isl, osl = p.predict_next()
    assert rate == pytest.approx(5.0, rel=0.3)
    assert isl == pytest.approx(2000.0, rel=0.3)
    assert osl == pytest.approx(200.0, rel=0.3)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_multivariate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'planner_bench.predictors.multivariate'`

- [ ] **Step 3: Write `planner_bench/predictors/multivariate.py`**

```python
"""Joint forecasting of request rate, ISL and OSL.

Dynamo runs three independent univariate predictors over three signals that are
obviously correlated, because ``BasePredictor.predict_next`` returns one scalar.
This interface does not fit that shape, which is part of what H3 measures, so it
is kept separate rather than bolted onto BasePredictor.
"""

from __future__ import annotations

import logging

import numpy as np

from planner_bench.predictors.tsfm import _forecaster

logger = logging.getLogger(__name__)


class TimesFMMultivariate:
    """TimesFM 3.0 forecasting (rate, isl, osl) as one multivariate series."""

    def __init__(self, context: int = 512, minimum_data_points: int = 8) -> None:
        self.context = context
        self.minimum_data_points = minimum_data_points
        self._rate: list[float] = []
        self._isl: list[float] = []
        self._osl: list[float] = []

    def add_observation(self, rate: float, isl: float, osl: float) -> None:
        self._rate.append(float(rate))
        self._isl.append(float(isl))
        self._osl.append(float(osl))

    def _last(self) -> tuple[float, float, float]:
        if not self._rate:
            return (0.0, 0.0, 0.0)
        return (self._rate[-1], self._isl[-1], self._osl[-1])

    def predict_next(self) -> tuple[float, float, float]:
        if len(self._rate) < self.minimum_data_points:
            return self._last()
        ctx = np.stack([
            np.asarray(self._rate[-self.context:], dtype=np.float32),
            np.asarray(self._isl[-self.context:], dtype=np.float32),
            np.asarray(self._osl[-self.context:], dtype=np.float32),
        ])
        try:
            out = _forecaster().predict(context=ctx, horizon=1, make_positive=True)
        except Exception:
            logger.debug("timesfm multivariate failed, using last observation", exc_info=True)
            return self._last()
        f = np.atleast_2d(out.forecast)
        values = tuple(float(f[i][0]) for i in range(3))
        if not all(np.isfinite(v) for v in values):
            return self._last()
        return (max(0.0, values[0]), max(0.0, values[1]), max(0.0, values[2]))
```

- [ ] **Step 4: Add the multivariate branch to `runner.py`**

Add `multivariate: bool = False` to `RunConfig`, then add this branch at the top of `run`,
before the three univariate predictors are constructed:

```python
    if config.multivariate:
        return _run_multivariate(series, config)
```

and add the function below `run`:

```python
def _run_multivariate(series: IntervalSeries, config: RunConfig) -> RunMetrics:
    """H3: one joint forecast of (rate, isl, osl) instead of three independent ones."""
    from planner_bench.predictors.multivariate import TimesFMMultivariate

    pred = TimesFMMultivariate()
    policy = PointPolicy(config.engine, config.targets, headroom=config.headroom)
    sim = Simulator(config.engine, config.targets)

    results, forecast_rates, actual_rates = [], [], []
    for i in range(len(series)):
        if i > 0:
            pred.add_observation(
                series.request_rate[i - 1], series.isl[i - 1], series.osl[i - 1]
            )
            rate, isl, osl = pred.predict_next()
        else:
            rate, isl, osl = series.request_rate[0], series.isl[0], series.osl[0]

        forecast = Forecast(
            rate=rate,
            isl=isl if isl > 0 else series.isl[0],
            osl=osl if osl > 0 else series.osl[0],
        )
        result = sim.run_interval(
            index=i,
            provision=policy.provision(forecast),
            rate=series.request_rate[i],
            isl=series.isl[i],
            osl=series.osl[i],
            interval_s=series.interval_s,
        )
        if i >= config.warmup:
            results.append(result)
            forecast_rates.append(forecast.rate)
            actual_rates.append(series.request_rate[i])

    return summarise(results, forecast_rates, actual_rates)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_multivariate.py -v`
Expected: 5 passed

- [ ] **Step 6: Produce the H3 result**

Run the multivariate configuration against univariate `timesfm` on the same workload and record both in `results/h3_burstgpt`. H3 holds if the multivariate run uses fewer GPU-hours at the matched violation rate.

- [ ] **Step 7: Commit**

```bash
git add planner_bench tests/test_multivariate.py results/
git commit -m "feat: multivariate TimesFM predictor, H3 result"
```

---

### Task 14: Calibration, README and the SageServe cross-check

The last task closes the three open questions from the spec and writes the document the repo is actually judged on.

**Files:**
- Create: `README.md`, `LICENSE`, `docs/CALIBRATION.md`
- Modify: `planner_bench/cli.py` (calibrated `DEFAULT_ENGINE`)

- [ ] **Step 1: Source the engine numbers**

Find a citable public benchmark giving prefill throughput (tokens/s), decode iteration time at batch 1, and the batch slowdown for one model on one GPU. vLLM's published performance dashboards and the Dynamo profiler outputs are the two candidates. Record the model, GPU, source URL and retrieval date in `docs/CALIBRATION.md`, then set `DEFAULT_ENGINE` from those values.

If no adequate public source is found, keep the current placeholder numbers and say so explicitly in `docs/CALIBRATION.md` and in the README's limitations section. An uncalibrated model with a stated caveat is defensible; an uncalibrated model presented as calibrated is not.

- [ ] **Step 2: Resolve the spin-up lead time question**

Search Dynamo's docs and Kubernetes deployment configuration for worker startup time. If a value is found, add `spinup_intervals: int = 0` to `RunConfig`, make the policy provision from a forecast that many intervals ahead, and note it. If no value is found, record in `docs/CALIBRATION.md` that lead time is assumed to be zero, and state in the README that this assumption favours every predictor equally and specifically understates the value of multi-step forecasting.

- [ ] **Step 3: Attempt the SageServe cross-check**

Clone `shashwatj07/SageServe` (MIT) and determine whether its simulator can be driven independently of its own scheduler. If yes, run one workload through both simulators and publish the delta. If no, record that in `docs/CALIBRATION.md` and say so in the README. Do not quietly drop it.

- [ ] **Step 4: Write `README.md`**

Required sections, in this order:

1. **What this measures.** Dynamo's SLA Planner picks worker counts from a one-step point forecast; this scores forecasters on GPU-hours and SLO violations rather than forecast error. State that ARIMA is the shipped default and therefore the incumbent.
2. **Results.** The H1, H2 and H3 tables, one per workload, never pooled. Report negative results with the same prominence as positive ones. Include the `oracle` versus `constant` gap first, because it bounds everything else.
3. **How to run it.** Install, download the trace, one command.
4. **How it works.** The four-stage pipeline and the fact that predictors only see history while the simulator always sees ground truth.
5. **Known limitations.** Written now, not later: the simulator is analytic and not an engine simulator; violation is decided per interval rather than per request; the engine profile is calibrated from a single public source (or is uncalibrated, if Step 1 failed); lead time is assumed to be zero (or the sourced value); the SageServe cross-check status.
6. **Licensing.** Code MIT. `planner_bench/predictors/vendored_base.py` is Apache-2.0 from NVIDIA Dynamo. BurstGPT is CC-BY-4.0. TimesFM 3.0 weights are non-commercial and non-production, which is why Chronos is included.

No em dashes. No dollar figures. No absolute cost claims.

- [ ] **Step 5: Add the MIT LICENSE**

Standard MIT text, `Copyright (c) 2026 Prajjwal Chittori`.

- [ ] **Step 6: Run the full suite and the CLI**

Run: `uv run pytest -v`
Expected: all pass.

Run: `uv run planner-bench --list-predictors`
Expected: `arima`, `chronos`, `constant`, `kalman`, `oracle`, `prophet`, `timesfm`.

- [ ] **Step 7: Commit**

```bash
git add README.md LICENSE docs/CALIBRATION.md planner_bench/cli.py
git commit -m "docs: README with results and limitations, engine calibration"
```

---

## Known gap against the spec

The spec lists two trace loaders; this plan implements one. A SageServe trace loader is
deliberately deferred rather than specified here, because its file format cannot be known
until that repository is read, and inventing a schema now would produce a task that fails
on contact. Task 14 Step 3 reads the repository for the simulator cross-check; the loader
is the first follow-up once the format is known, and it slots in beside
`traces/burstgpt.py` with no changes to any other module. Until it lands, the README
reports one trace family and says so.

## After the plan

Deliverable 3 from the spec is conditional and deliberately not a task here: **if and only if H2 holds**, open an issue on `ai-dynamo/dynamo` proposing an optional `predict_quantiles()` on `BasePredictor`, linking this benchmark as evidence. An issue first, never a surprise pull request. If H2 does not hold, there is no issue to open and the README says so.
