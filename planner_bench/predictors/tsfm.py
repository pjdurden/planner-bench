"""Time-series foundation model predictors behind Dynamo's predictor interface.

TimesFM 3.0 weights are released under timesfm-non-commercial-license-v1.0 and
are restricted to non-commercial, non-production use. Chronos weights are
Apache-2.0 and are included so the same question has a commercially usable
answer.

The model is a module-level singleton. A headroom sweep instantiates predictors
many times over, and loading over a gigabyte of weights per instance would make
the benchmark unusable.

A missing optional extra (timesfm3, chronos, torch) is a configuration error,
not a forecasting failure, and is deliberately NOT routed through the ordinary
fallback-to-last-value path: raising ImportError from the lazy import inside
_forecaster()/_pipeline() is caught here and re-raised as a message naming the
pip extra to install, before the generic except-Exception fallback handler
ever sees it. Left unguarded, a missing extra would silently degrade an entire
run to last-value prediction while producing a result that looks legitimate,
which is exactly the degraded-baseline failure mode
_FallbackTrackingMixin exists to catch for the classical predictors -- this is
the same failure mode arriving through a different door (an absent library
rather than a fit that raised), so it gets the same "never silently
downgrade" treatment, just ahead of the fallback path instead of through it.
"""

from __future__ import annotations

import logging

import numpy as np

from planner_bench.predictors.classical import _FallbackTrackingMixin
from planner_bench.predictors.vendored_base import BasePredictor

logger = logging.getLogger(__name__)

_FORECASTER = None
# Keyed by model_name so two ChronosPredictor instances with different model
# names don't silently share the wrong pipeline.
_CHRONOS: dict[str, object] = {}
_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _missing_extra(name: str, extra: str) -> ModuleNotFoundError:
    """Mirror registry.get_predictor's message shape for a missing extra."""
    return ModuleNotFoundError(
        f"predictor {name!r} requires the {extra!r} extra: "
        f"pip install 'planner-bench[{extra}]'"
    )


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
        # Memo for _forecast(), keyed on len(data_buffer). predict_next() and
        # predict_quantiles() both call _forecast(); under policy="quantile"
        # the runner calls both on the same interval, and without this cache
        # that meant two model forward passes (twice the dominant cost of a
        # run) and, on a failing interval, fallback_count incremented twice
        # for what is really one failure. The key changes the moment a new
        # data point arrives, which is all the invalidation a strictly
        # growing buffer needs.
        self._forecast_cache_key: int | None = None
        self._forecast_cache_value: tuple[float, dict[float, float]] | None = None

    def _forecast(self) -> tuple[float, dict[float, float]] | None:
        key = len(self.data_buffer)
        if self._forecast_cache_key != key:
            value = self._compute_forecast()
            self._forecast_cache_key = key
            self._forecast_cache_value = value
        return self._forecast_cache_value

    def _compute_forecast(self) -> tuple[float, dict[float, float]] | None:
        if len(self.data_buffer) < self.minimum_data_points:
            return None
        ctx = np.asarray(self.data_buffer[-self.context:], dtype=np.float32)
        try:
            out = _forecaster().predict(
                context=ctx.reshape(1, -1), horizon=1,
                return_quantiles=True, make_positive=True,
            )
        except ImportError as exc:
            # A missing timesfm3 install must never be recorded as a
            # fallback: it is not a forecast that failed, it is a run that
            # was never able to forecast at all.
            raise _missing_extra("timesfm", "timesfm") from exc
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
        # Memo for _quantiles(), keyed on len(data_buffer). Same reasoning as
        # TimesFMPredictor's cache: predict_next() and predict_quantiles()
        # both call _quantiles(), and under policy="quantile" the runner
        # calls both on the same interval.
        self._quantiles_cache_key: int | None = None
        self._quantiles_cache_value: dict[float, float] | None = None

    def _pipeline(self):
        if self.model_name not in _CHRONOS:
            import torch
            from chronos import BaseChronosPipeline

            _CHRONOS[self.model_name] = BaseChronosPipeline.from_pretrained(
                self.model_name, device_map="cpu", torch_dtype=torch.float32
            )
        return _CHRONOS[self.model_name]

    def _quantiles(self) -> dict[float, float] | None:
        key = len(self.data_buffer)
        if self._quantiles_cache_key != key:
            value = self._compute_quantiles()
            self._quantiles_cache_key = key
            self._quantiles_cache_value = value
        return self._quantiles_cache_value

    def _compute_quantiles(self) -> dict[float, float] | None:
        if len(self.data_buffer) < self.minimum_data_points:
            return None
        try:
            import torch

            ctx = torch.tensor(self.data_buffer[-self.context:], dtype=torch.float32)
            q, _ = self._pipeline().predict_quantiles(
                ctx, prediction_length=1, quantile_levels=_QUANTILE_LEVELS
            )
        except ImportError as exc:
            # Covers both a missing chronos-forecasting install and a missing
            # torch install: either way, this is a configuration error, not a
            # forecasting failure, and must never be recorded as a fallback.
            raise _missing_extra("chronos", "chronos") from exc
        except Exception as exc:
            self._record_fallback(exc)
            return None
        arr = q[0, 0].tolist()
        return {lvl: float(v) for lvl, v in zip(_QUANTILE_LEVELS, arr)}

    def predict_next(self) -> float:
        q = self._quantiles()
        if q is None:
            return self.get_last_value()
        value = q[0.5]
        return max(0.0, value) if np.isfinite(value) else self.get_last_value()

    def predict_quantiles(self, levels: list[float]) -> dict[float, float]:
        q = self._quantiles()
        if q is None:
            last = self.get_last_value()
            return {lvl: last for lvl in levels}
        return {lvl: max(0.0, _nearest(q, lvl)) for lvl in levels}


def _nearest(quantiles: dict[float, float], level: float) -> float:
    """Pick the produced quantile closest to the requested level."""
    return quantiles[min(quantiles, key=lambda k: abs(k - level))]
