import pytest

chronos = pytest.importorskip("chronos")

from planner_bench.predictors.tsfm import ChronosPredictor  # noqa: E402


def test_falls_back_to_last_value_before_minimum_data_points():
    p = ChronosPredictor()
    p.add_data_point(4.0)
    assert p.predict_next() == 4.0


def test_predicts_a_finite_non_negative_value():
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    out = p.predict_next()
    assert out == out and out < float("inf") and out >= 0.0


def test_tracks_a_constant_series():
    p = ChronosPredictor()
    for _ in range(60):
        p.add_data_point(5.0)
    assert p.predict_next() == pytest.approx(5.0, rel=0.3)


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


def test_the_model_is_loaded_once_across_instances():
    from planner_bench.predictors import tsfm

    tsfm._CHRONOS = None
    a, b = ChronosPredictor(), ChronosPredictor()
    for v in range(1, 60):
        a.add_data_point(float(v))
        b.add_data_point(float(v))
    a.predict_next()
    first = tsfm._CHRONOS
    b.predict_next()
    assert tsfm._CHRONOS is first


def test_fallback_count_is_zero_on_a_healthy_run():
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))
    p.predict_next()
    assert p.fallback_count == 0


def test_fallback_count_increments_when_the_model_call_raises(monkeypatch):
    # amazon/chronos-bolt-small resolves to ChronosBoltPipeline, which
    # overrides predict_quantiles, so the base class must not be patched here.
    p = ChronosPredictor()
    for v in range(1, 60):
        p.add_data_point(float(v))

    def boom(self, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(chronos.ChronosBoltPipeline, "predict_quantiles", boom)
    result = p.predict_next()
    assert p.fallback_count == 1
    assert result == p.get_last_value()
