"""The three non-trivial predictors Dynamo ships, wrapped over the same libraries.

Every one of them falls back to the last observed value rather than raising. A
predictor that throws mid-run would distort the benchmark for a reason that has
nothing to do with forecast quality.

Each predictor also counts how many times its fit raised and it had to fall
back. A predictor that fails on every call (say from a library version skew)
would otherwise degrade into last-value prediction silently, and since ARIMA is
Dynamo's shipped default, a silently degraded ARIMA would make any later "we
beat the baseline" claim an artifact of a broken baseline rather than a real
result.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np

from planner_bench.predictors.vendored_base import BasePredictor

logger = logging.getLogger(__name__)


class _FallbackTrackingMixin:
    """Counts and logs exception-driven fallbacks to the last observed value.

    Only fallbacks caused by the underlying fit raising are counted here, not
    the ordinary cold-start path (fewer than minimum_data_points samples),
    which is expected and not a symptom of anything going wrong.
    """

    def _init_fallback_tracking(self) -> None:
        self.fallback_count = 0
        self._fallback_warned = False

    def _record_fallback(self, exc: Exception) -> float:
        self.fallback_count += 1
        if not self._fallback_warned:
            self._fallback_warned = True
            logger.warning(
                "%s: fit failed, falling back to last value (%s: %s)",
                type(self).__name__, type(exc).__name__, exc,
            )
        else:
            logger.debug(
                "%s: fit failed, falling back to last value", type(self).__name__,
                exc_info=True,
            )
        return self.get_last_value()


class ARIMAPredictor(_FallbackTrackingMixin, BasePredictor):
    """Auto-ARIMA, the predictor Dynamo uses by default."""

    def __init__(self, minimum_data_points: int = 5) -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self._init_fallback_tracking()

    def predict_next(self) -> float:
        if len(self.data_buffer) < self.minimum_data_points:
            return self.get_last_value()
        # Check if all values are the same (constant data)
        # pmdarima will predict 0 for constant data, we need to correct its prediction
        if len(set(self.data_buffer)) == 1:
            return float(self.data_buffer[0])
        import pmdarima

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = pmdarima.auto_arima(
                    np.asarray(self.data_buffer, dtype=float),
                    seasonal=False, suppress_warnings=True, error_action="ignore",
                )
                value = float(model.predict(n_periods=1)[0])
        except Exception as exc:
            return self._record_fallback(exc)
        return _sanitise(value, self.get_last_value())


class KalmanPredictor(_FallbackTrackingMixin, BasePredictor):
    """Local linear trend Kalman filter: fast online forecasting with smoothing."""

    def __init__(self, minimum_data_points: int = 5) -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self._init_fallback_tracking()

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
        except Exception as exc:
            return self._record_fallback(exc)
        return _sanitise(value, self.get_last_value())


class ProphetPredictor(_FallbackTrackingMixin, BasePredictor):
    """Prophet over a synthetic daily index. Window matches Dynamo's default of 50."""

    def __init__(self, minimum_data_points: int = 5, window_size: int = 50) -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self.window_size = window_size
        self._init_fallback_tracking()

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
        except Exception as exc:
            return self._record_fallback(exc)
        return _sanitise(value, self.get_last_value())


def _sanitise(value: float, fallback: float) -> float:
    """Reject NaN, inf and negative rates; clamp to a non-negative finite number."""
    if not np.isfinite(value):
        return fallback
    return max(0.0, value)
