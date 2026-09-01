"""Name to predictor class. Optional predictors are imported lazily so that
missing extras produce a clear error only when that predictor is requested."""

from __future__ import annotations

from planner_bench.predictors.vendored_base import BasePredictor

_BUILTIN: dict[str, str] = {
    "constant": "planner_bench.predictors.simple:ConstantPredictor",
    "oracle": "planner_bench.predictors.simple:OraclePredictor",
    "arima": "planner_bench.predictors.classical:ARIMAPredictor",
    "kalman": "planner_bench.predictors.classical:KalmanPredictor",
    "prophet": "planner_bench.predictors.classical:ProphetPredictor",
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
