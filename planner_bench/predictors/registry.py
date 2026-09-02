"""Name to predictor class, imported lazily so that a missing optional extra
is only ever hit when that predictor is actually requested.

``get_predictor`` resolves each predictor's module the first time it is
requested. If that import raises ``ModuleNotFoundError``, this module checks
``_EXTRA_FOR`` and, for a name listed there, re-raises with a message naming
the pip extra to install instead of the raw missing-library error.

In practice this branch is unreachable for every predictor currently
registered: none of them imports its heavy dependency at module scope, so
``importlib.import_module`` never fails on a missing library in the first
place, regardless of whether the name is in ``_EXTRA_FOR``.

For ``timesfm`` and ``chronos``, the clear extra-naming error instead comes
from ``planner_bench.predictors.tsfm`` at the point of the model call, not
from this registry (see ``tsfm.py``'s module docstring).

For the classical predictors (``arima``, ``kalman``, ``prophet``), a missing
dependency surfaces as a plain ``ModuleNotFoundError`` naming the library,
not the extra -- their lazy imports inside ``predict_next`` sit outside the
try/except block that catches fit failures.
"""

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
