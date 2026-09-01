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
                    # pmdarima's "auto" intercept detection is unreliable on a
                    # zero-variance (constant) series: it silently drops the
                    # intercept and the model then always predicts 0 instead of
                    # tracking the constant. Force it on so a flat series is
                    # forecast as flat, not as zero.
                    with_intercept=True,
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
