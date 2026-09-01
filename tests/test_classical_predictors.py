import pytest

pytest.importorskip("pmdarima")
pytest.importorskip("filterpy")
pytest.importorskip("prophet")

from planner_bench.predictors.classical import (  # noqa: E402
    ARIMAPredictor, KalmanPredictor, ProphetPredictor,
)

CLASSES = [ARIMAPredictor, KalmanPredictor, ProphetPredictor]


@pytest.mark.parametrize("cls", CLASSES)
def test_falls_back_to_last_value_before_minimum_data_points(cls):
    p = cls()
    p.add_data_point(4.0)
    assert p.predict_next() == 4.0


@pytest.mark.parametrize("cls", CLASSES)
def test_predicts_a_finite_non_negative_number_on_a_ramp(cls):
    p = cls()
    for v in range(1, 40):
        p.add_data_point(float(v))
    out = p.predict_next()
    assert out == out and out != float("inf")  # not NaN, not inf
    assert out >= 0.0


@pytest.mark.parametrize("cls", CLASSES)
def test_tracks_a_constant_series(cls):
    p = cls()
    for _ in range(40):
        p.add_data_point(5.0)
    assert p.predict_next() == pytest.approx(5.0, rel=0.25)


@pytest.mark.parametrize("cls", CLASSES)
def test_never_raises_on_a_degenerate_series(cls):
    p = cls()
    for v in [1.0] + [0.0] * 30:
        p.add_data_point(v)
    p.predict_next()  # must not raise


def test_arima_constant_series_returns_the_exact_constant():
    # ARIMA short-circuits constant data instead of fitting, matching
    # upstream Dynamo: pmdarima predicts 0 for a zero-variance series, so
    # the exact value must come from the short-circuit, not the model.
    p = ARIMAPredictor()
    for _ in range(40):
        p.add_data_point(5.0)
    assert p.predict_next() == 5.0

