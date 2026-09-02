"""TimesFMPredictor tests.

Tests that construct the real model (anything that reaches minimum_data_points
without mocking the loader) are marked `network`: loading TimesFM, even from a
warm Hugging Face cache, still makes an outbound metadata request, and on a
cold cache downloads ~1.3GB. They are skipped by default (see
pyproject.toml's `addopts = "-m 'not network'"`) and run with:

    pytest -m network tests/test_tsfm_predictors.py

Tests that stay below minimum_data_points, or that replace the module-level
_forecaster() loader with a stub, never touch the real model and are not
marked: they are safe and fast to run by default.
"""

import numpy as np
import pytest

timesfm3 = pytest.importorskip("timesfm3")

from planner_bench.predictors.tsfm import TimesFMPredictor  # noqa: E402


def test_falls_back_to_last_value_before_minimum_data_points():
    p = TimesFMPredictor()
    p.add_data_point(4.0)
    assert p.predict_next() == 4.0


@pytest.mark.network
def test_predicts_a_finite_non_negative_value():
    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    out = p.predict_next()
    assert out == out and out < float("inf") and out >= 0.0


@pytest.mark.network
def test_tracks_a_constant_series():
    p = TimesFMPredictor()
    for _ in range(60):
        p.add_data_point(5.0)
    assert p.predict_next() == pytest.approx(5.0, rel=0.3)


@pytest.mark.network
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


@pytest.mark.network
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


@pytest.mark.network
def test_fallback_count_is_zero_on_a_healthy_run():
    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    p.predict_next()
    assert p.fallback_count == 0


def test_fallback_count_increments_when_the_model_call_raises(monkeypatch):
    from planner_bench.predictors import tsfm

    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    class _Boom:
        def predict(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(tsfm, "_forecaster", lambda: _Boom())
    result = p.predict_next()
    assert p.fallback_count == 1
    assert result == p.get_last_value()


class _CountingForecaster:
    """Stands in for the real TimesFM3Forecaster: records how many times
    predict() is actually invoked, without touching real weights."""

    def __init__(self, forecast_value: float = 5.0) -> None:
        self.calls = 0
        self.forecast_value = forecast_value

    def predict(self, *args, **kwargs):
        self.calls += 1

        class _Out:
            pass

        out = _Out()
        out.forecast = np.array([[self.forecast_value]])
        out.quantiles = None
        return out


def test_predict_next_then_predict_quantiles_makes_one_underlying_call(monkeypatch):
    """Task 13 directed fix: both methods route through the same cached
    _forecast() for the same interval, so calling both on one interval must
    hit the model exactly once, not twice."""
    from planner_bench.predictors import tsfm

    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    fake = _CountingForecaster()
    monkeypatch.setattr(tsfm, "_forecaster", lambda: fake)

    p.predict_next()
    p.predict_quantiles([0.1, 0.5, 0.9])

    assert fake.calls == 1


def test_a_new_data_point_invalidates_the_cache(monkeypatch):
    """The memo is keyed on len(data_buffer), so a new interval's worth of
    data must trigger a fresh model call rather than reusing the stale one."""
    from planner_bench.predictors import tsfm

    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    fake = _CountingForecaster()
    monkeypatch.setattr(tsfm, "_forecaster", lambda: fake)

    p.predict_next()
    p.add_data_point(60.0)
    p.predict_next()

    assert fake.calls == 2


def test_a_failing_interval_increments_fallback_count_exactly_once(monkeypatch):
    """Before the fix, predict_next() and predict_quantiles() each drove
    their own call to the failing model, so one bad interval under
    policy='quantile' silently doubled fallback_count."""
    from planner_bench.predictors import tsfm

    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    class _Boom:
        def predict(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(tsfm, "_forecaster", lambda: _Boom())
    p.predict_next()
    p.predict_quantiles([0.1, 0.5, 0.9])

    assert p.fallback_count == 1


def test_missing_extra_raises_instead_of_silently_falling_back(monkeypatch):
    """The real failure path for a missing timesfm3 install: _forecaster()
    itself raises ImportError (from `from timesfm3 import ...`), not the
    model call inside it. predict_next must propagate a clear, extra-naming
    error, not swallow it as an ordinary fallback -- a whole run silently
    degraded to last-value would look like a legitimate result.
    """
    from planner_bench.predictors import tsfm

    p = TimesFMPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    def raise_missing(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'timesfm3'")

    monkeypatch.setattr(tsfm, "_forecaster", raise_missing)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        p.predict_next()

    message = str(excinfo.value)
    assert "pip install" in message
    assert "planner-bench[timesfm]" in message
    assert p.fallback_count == 0
