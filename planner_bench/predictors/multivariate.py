"""Joint forecasting of request rate, ISL and OSL.

Dynamo runs three independent univariate predictors over three signals that are
obviously correlated, because ``BasePredictor.predict_next`` returns one scalar.
This interface does not fit that shape, which is part of what H3 measures, so it
is kept separate rather than bolted onto BasePredictor.
"""

from __future__ import annotations

import logging

import numpy as np

from planner_bench.predictors.tsfm import _forecaster, _missing_extra

logger = logging.getLogger(__name__)


class TimesFMMultivariate:
    """TimesFM 3.0 forecasting (rate, isl, osl) as one multivariate series."""

    def __init__(self, context: int = 512, minimum_data_points: int = 8) -> None:
        self.context = context
        self.minimum_data_points = minimum_data_points
        self._rate: list[float] = []
        self._isl: list[float] = []
        self._osl: list[float] = []
        # Same invariant _FallbackTrackingMixin enforces for the classical
        # predictors: a degradation to the last observation must be counted,
        # not silently swallowed, or a published H3 number carries no evidence
        # about whether the model actually ran. runner.py's
        # getattr(pred, "fallback_count", 0) picks this up the same way it
        # already does for ARIMA/Kalman/Prophet.
        self.fallback_count = 0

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
        except ImportError as exc:
            # Same invariant as TimesFMPredictor._compute_forecast: a missing
            # timesfm3 install is a configuration error, not a forecast that
            # failed, and must never be swallowed into a silently degraded
            # last-observation run.
            raise _missing_extra("timesfm", "timesfm") from exc
        except Exception:
            self.fallback_count += 1
            logger.debug("timesfm multivariate failed, using last observation", exc_info=True)
            return self._last()
        f = np.atleast_2d(out.forecast)
        values = tuple(float(f[i][0]) for i in range(3))
        if not all(np.isfinite(v) for v in values):
            self.fallback_count += 1
            return self._last()
        return (max(0.0, values[0]), max(0.0, values[1]), max(0.0, values[2]))
