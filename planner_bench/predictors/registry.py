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
    "timesfm": "planner_bench.predictors.tsfm:TimesFMPredictor",
    "chronos": "planner_bench.predictors.tsfm:ChronosPredictor",
}

# Predictor name -> optional-dependencies extra it needs, from pyproject.toml.
# Used only to turn a bare ModuleNotFoundError into a message that names the
# extra to install. Predictors not listed here (constant, oracle, and the
# classical trio, which import their own libraries lazily inside
# predict_next rather than at module import time) never hit this path.
_EXTRA_FOR: dict[str, str] = {
    "timesfm": "timesfm",
    "chronos": "chronos",
}


def get_predictor(name: str) -> type[BasePredictor]:
    """Resolve a predictor name to its class, importing lazily.

    If the predictor's module fails to import because a required optional
    extra is missing, the raw ModuleNotFoundError (which names the vendored
    library, e.g. 'timesfm3', not the pip extra a user would look for) is
    re-raised with a message naming the extra to install instead.
    """
    if name not in _BUILTIN:
        raise KeyError(f"unknown predictor {name!r}; known: {sorted(_BUILTIN)}")
    import importlib

    module_path, _, cls_name = _BUILTIN[name].partition(":")
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        extra = _EXTRA_FOR.get(name)
        if extra is None:
            raise
        raise ModuleNotFoundError(
            f"predictor {name!r} requires the {extra!r} extra: "
            f"pip install 'planner-bench[{extra}]'"
        ) from exc
    return getattr(module, cls_name)


def register(name: str, target: str) -> None:
    """Register a predictor as 'module.path:ClassName'."""
    _BUILTIN[name] = target


def available() -> list[str]:
    return sorted(_BUILTIN)
