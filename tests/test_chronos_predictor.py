"""ChronosPredictor tests.

Tests that construct the real model (anything that reaches minimum_data_points
without mocking the loader) are marked `network`: loading Chronos, even from a
warm Hugging Face cache, still makes an outbound metadata request, and on a
cold cache downloads the model weights. They are skipped by default (see
pyproject.toml's `addopts = "-m 'not network'"`) and run with:

    pytest -m network tests/test_chronos_predictor.py

Tests that stay below minimum_data_points, or that replace the _pipeline()
loader (or its return value) with a stub before any real weights would load,
never touch the real model and are not marked: they are safe and fast to run
by default.
"""

import sys

import numpy as np
import pytest

chronos = pytest.importorskip("chronos")

from planner_bench.predictors.tsfm import _QUANTILE_LEVELS, ChronosPredictor  # noqa: E402

_LEVELS = _QUANTILE_LEVELS


def test_falls_back_to_last_value_before_minimum_data_points():
    p = ChronosPredictor()
    p.add_data_point(4.0)
    assert p.predict_next() == 4.0


@pytest.mark.network
def test_predicts_a_finite_non_negative_value():
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    out = p.predict_next()
    assert out == out and out < float("inf") and out >= 0.0


@pytest.mark.network
def test_tracks_a_constant_series():
    p = ChronosPredictor()
    for _ in range(60):
        p.add_data_point(5.0)
    assert p.predict_next() == pytest.approx(5.0, rel=0.3)


@pytest.mark.network
def test_quantiles_are_ordered_and_bracket_the_median():
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    q = p.predict_quantiles([0.1, 0.5, 0.9])
    assert q[0.1] <= q[0.5] <= q[0.9]


def test_quantiles_fall_back_to_the_point_forecast_when_cold():
    p = ChronosPredictor()
    p.add_data_point(4.0)
    q = p.predict_quantiles([0.1, 0.5, 0.9])
    assert q[0.1] == q[0.5] == q[0.9] == 4.0


@pytest.mark.network
def test_the_model_is_loaded_once_across_instances():
    from planner_bench.predictors import tsfm

    tsfm._CHRONOS.clear()
    a, b = ChronosPredictor(), ChronosPredictor()
    for v in range(1, 60):
        a.add_data_point(float(v))
        b.add_data_point(float(v))
    a.predict_next()
    first = tsfm._CHRONOS[a.model_name]
    b.predict_next()
    assert tsfm._CHRONOS[b.model_name] is first


@pytest.mark.network
def test_fallback_count_is_zero_on_a_healthy_run():
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    p.predict_next()
    assert p.fallback_count == 0


@pytest.mark.network
def test_fallback_count_increments_when_the_model_call_raises(monkeypatch):
    # amazon/chronos-bolt-small resolves to ChronosBoltPipeline, which
    # overrides predict_quantiles, so the base class must not be patched here.
    # This still loads the real pipeline via _pipeline() before the mocked
    # call raises, so it is marked network like the other model-loading tests.
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    def boom(self, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(chronos.ChronosBoltPipeline, "predict_quantiles", boom)
    result = p.predict_next()
    assert p.fallback_count == 1
    assert result == p.get_last_value()


def test_predict_next_then_predict_quantiles_makes_one_underlying_call(monkeypatch):
    """Task 13 directed fix: both methods route through the same cached
    _quantiles() for the same interval, so calling both on one interval must
    hit the pipeline exactly once, not twice."""
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    calls = []

    class _FakePipeline:
        def predict_quantiles(self, *args, **kwargs):
            calls.append(1)
            q = np.array([[[1.0] * len(_LEVELS)]])
            return q, None

    monkeypatch.setattr(p, "_pipeline", lambda: _FakePipeline())
    p.predict_next()
    p.predict_quantiles([0.1, 0.5, 0.9])

    assert len(calls) == 1


def test_a_new_data_point_invalidates_the_cache(monkeypatch):
    """The memo is keyed on len(data_buffer), so a new interval's worth of
    data must trigger a fresh pipeline call rather than reusing the stale
    one."""
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    calls = []

    class _FakePipeline:
        def predict_quantiles(self, *args, **kwargs):
            calls.append(1)
            q = np.array([[[1.0] * len(_LEVELS)]])
            return q, None

    monkeypatch.setattr(p, "_pipeline", lambda: _FakePipeline())
    p.predict_next()
    p.add_data_point(60.0)
    p.predict_next()

    assert len(calls) == 2


def test_a_failing_interval_increments_fallback_count_exactly_once(monkeypatch):
    """Before the fix, predict_next() and predict_quantiles() each drove
    their own call to the failing pipeline, so one bad interval under
    policy='quantile' silently doubled fallback_count."""
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    class _FakePipeline:
        def predict_quantiles(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(p, "_pipeline", lambda: _FakePipeline())
    p.predict_next()
    p.predict_quantiles([0.1, 0.5, 0.9])

    assert p.fallback_count == 1


def test_missing_extra_raises_instead_of_silently_falling_back(monkeypatch):
    """The real failure path for a missing chronos-forecasting install:
    _pipeline() itself raises ImportError (from `from chronos import ...`).
    predict_next must propagate a clear, extra-naming error, not swallow it
    as an ordinary fallback.
    """
    from planner_bench.predictors import tsfm

    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    def raise_missing(self):
        raise ModuleNotFoundError("No module named 'chronos'")

    monkeypatch.setattr(tsfm.ChronosPredictor, "_pipeline", raise_missing)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        p.predict_next()

    message = str(excinfo.value)
    assert "pip install" in message
    assert "planner-bench[chronos]" in message
    assert p.fallback_count == 0


def test_missing_torch_raises_the_same_extra_message_instead_of_crashing(monkeypatch):
    """Chronos also needs torch. Before the fix, `import torch` inside
    _quantiles() sat outside any try/except, so a missing torch produced an
    uncaught ImportError straight out of predict_next -- the exact raw crash
    this task exists to replace. Simulated by forcing `import torch` to fail,
    the standard sys.modules trick for a module that IS actually installed
    here but needs to look absent for this one call.
    """
    from planner_bench.predictors import tsfm

    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        p.predict_next()

    message = str(excinfo.value)
    assert "pip install" in message
    assert "planner-bench[chronos]" in message
    assert p.fallback_count == 0


def test_predict_next_falls_back_when_the_median_quantile_is_not_finite(monkeypatch):
    """q[0.5] feeding straight into max(0.0, ...) with no finiteness guard
    means max(0.0, inf) == inf leaks out of predict_next and poisons every
    downstream aggregate. TimesFMPredictor already guards this; Chronos must
    too.
    """
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    monkeypatch.setattr(p, "_quantiles", lambda: {0.5: float("inf")})

    assert p.predict_next() == p.get_last_value()


def test_a_different_model_name_gets_its_own_cached_pipeline(monkeypatch):
    """The singleton must be keyed on model_name: two instances constructed
    with different model names must not silently share the first one's
    pipeline. Uses a fake from_pretrained so this never loads real weights.
    """
    from planner_bench.predictors import tsfm

    tsfm._CHRONOS.clear()
    calls = []

    class _FakePipeline:
        def __init__(self, name):
            self.name = name

    def fake_from_pretrained(name, **kwargs):
        calls.append(name)
        return _FakePipeline(name)

    monkeypatch.setattr(chronos.BaseChronosPipeline, "from_pretrained", fake_from_pretrained)

    a = ChronosPredictor(model_name="model-a")
    b = ChronosPredictor(model_name="model-b")

    pipeline_a = a._pipeline()
    pipeline_b = b._pipeline()

    assert pipeline_a.name == "model-a"
    assert pipeline_b.name == "model-b"
    assert pipeline_a is not pipeline_b
    assert calls == ["model-a", "model-b"]

    # And a second instance with the SAME model name reuses the cached one.
    c = ChronosPredictor(model_name="model-a")
    assert c._pipeline() is pipeline_a
    assert calls == ["model-a", "model-b"]
