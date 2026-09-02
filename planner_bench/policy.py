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

    def _size(self, rate: float, per_engine_rps: float, what: str, seq_len: float) -> int:
        if per_engine_rps <= 0:
            if seq_len <= 0:
                # No work of this kind in the interval (an empty bin's carried
                # zero, for example), not an unmeetable SLA. Provision the
                # floor rather than treating absence of work as infeasible.
                return self.min_workers
            raise ValueError(
                f"engine cannot meet the {what} target at this sequence length"
            )
        return max(self.min_workers, math.ceil(rate / per_engine_rps))

    def provision(self, forecast: Forecast) -> Provision:
        rate = max(0.0, forecast.rate) * self.headroom
        return Provision(
            n_prefill=self._size(
                rate, self.engine.prefill_rps(forecast.isl, self.targets.ttft_s), "TTFT",
                forecast.isl,
            ),
            n_decode=self._size(
                rate, self.engine.decode_rps(forecast.osl, self.targets.itl_s), "ITL",
                forecast.osl,
            ),
        )


@dataclass(frozen=True)
class QuantilePolicy:
    """Provision for a forecast quantile rather than a point estimate.

    This is the H2 treatment. Dynamo's ``predict_next() -> float`` cannot express
    uncertainty, so a predictor without quantiles degrades to the point policy,
    which is precisely the status quo this is being compared against. That
    fallback is not a convenience: it is what makes the comparison honest, since
    a predictor that cannot express uncertainty simply IS the point policy.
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
