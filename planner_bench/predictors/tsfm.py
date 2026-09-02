"""Time-series foundation model predictors behind Dynamo's predictor interface.

TimesFM 3.0 weights are released under timesfm-non-commercial-license-v1.0 and
are restricted to non-commercial, non-production use. Chronos weights are
Apache-2.0 and are included so the same question has a commercially usable
answer.

The model is a module-level singleton. A headroom sweep instantiates predictors
many times over, and loading over a gigabyte of weights per instance would make
the benchmark unusable.
"""

from __future__ import annotations

import logging

import numpy as np

from planner_bench.predictors.classical import _FallbackTrackingMixin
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


class TimesFMPredictor(_FallbackTrackingMixin, BasePredictor):
    """Zero-shot TimesFM 3.0, one step ahead."""

    def __init__(self, minimum_data_points: int = 8, context: int = 512) -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self.context = context
        self._init_fallback_tracking()

    def _forecast(self) -> tuple[float, dict[float, float]] | None:
        if len(self.data_buffer) < self.minimum_data_points:
            return None
        ctx = np.asarray(self.data_buffer[-self.context:], dtype=np.float32)
        try:
            out = _forecaster().predict(
                context=ctx.reshape(1, -1), horizon=1,
                return_quantiles=True, make_positive=True,
            )
        except Exception as exc:
            self._record_fallback(exc)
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


class ChronosPredictor(_FallbackTrackingMixin, BasePredictor):
    """Amazon Chronos, Apache-2.0 weights. Same interface as TimesFMPredictor."""

    def __init__(self, minimum_data_points: int = 8, context: int = 512,
                 model_name: str = "amazon/chronos-bolt-small") -> None:
        super().__init__(minimum_data_points=minimum_data_points)
        self.context = context
        self.model_name = model_name
        self._init_fallback_tracking()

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
                ctx, prediction_length=1, quantile_levels=_QUANTILE_LEVELS
            )
        except Exception as exc:
            self._record_fallback(exc)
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
