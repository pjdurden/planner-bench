"""TimesFMMultivariate tests.

H3's vehicle: one joint forecast of (rate, isl, osl) instead of three
independent univariate ones (see planner_bench/predictors/multivariate.py).

Same network-marking convention as test_tsfm_predictors.py: tests that reach
minimum_data_points without mocking the loader touch the real model and are
marked `network` (skipped by default, see pyproject.toml's
addopts = "-m 'not network'"). The brief's Step 1 draft of this file did not
mark any of these -- reaching minimum_data_points unmocked would have made
these hit the real TimesFM model (and, on a cold cache, the network) on every
default `pytest` run, which the project's own "no network in default-selected
tests" rule forbids and which every sibling predictor test file (tsfm,
chronos) already treats as network-marked. Corrected here rather than
weakened: the assertions are unchanged, only the markers.
"""

import pytest

pytest.importorskip("timesfm3")

from planner_bench.predictors.multivariate import TimesFMMultivariate  # noqa: E402


@pytest.mark.network
def test_returns_three_values():
    p = TimesFMMultivariate()
    for i in range(1, 60):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)
    out = p.predict_next()
    assert len(out) == 3


@pytest.mark.network
def test_all_three_are_finite_and_non_negative():
    p = TimesFMMultivariate()
    for i in range(1, 60):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)
    for v in p.predict_next():
        assert v == v and v < float("inf") and v >= 0.0


def test_falls_back_to_last_observation_when_cold():
    p = TimesFMMultivariate()
    p.add_observation(rate=4.0, isl=2000.0, osl=200.0)
    assert p.predict_next() == (4.0, 2000.0, 200.0)


def test_falls_back_before_any_observation():
    assert TimesFMMultivariate().predict_next() == (0.0, 0.0, 0.0)


@pytest.mark.network
def test_tracks_constant_series_on_all_three_channels():
    p = TimesFMMultivariate()
    for _ in range(60):
        p.add_observation(rate=5.0, isl=2000.0, osl=200.0)
    rate, isl, osl = p.predict_next()
    assert rate == pytest.approx(5.0, rel=0.3)
    assert isl == pytest.approx(2000.0, rel=0.3)
    assert osl == pytest.approx(200.0, rel=0.3)


# --- Mocked coverage of the same behaviour, safe and fast by default ---


def test_joint_call_returns_three_channels_from_a_stacked_context(monkeypatch):
    """Proves the "multi-row context, one call" shape without real weights:
    a single predict() call returning a (3, horizon) forecast array must be
    unpacked into (rate, isl, osl) rather than three separate model calls."""
    from planner_bench.predictors import multivariate

    calls = []

    class _Fake:
        def predict(self, *args, **kwargs):
            calls.append(kwargs.get("context"))

            class _Out:
                forecast = None

            out = _Out()
            out.forecast = [[9.0], [3000.0], [300.0]]
            return out

    monkeypatch.setattr(multivariate, "_forecaster", lambda: _Fake())

    p = TimesFMMultivariate()
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)

    assert p.predict_next() == (9.0, 3000.0, 300.0)
    assert len(calls) == 1
    assert calls[0].shape == (3, 9)


def test_falls_back_to_last_observation_when_the_model_call_raises(monkeypatch):
    from planner_bench.predictors import multivariate

    class _Boom:
        def predict(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(multivariate, "_forecaster", lambda: _Boom())

    p = TimesFMMultivariate()
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)

    assert p.predict_next() == (9.0, 2000.0, 200.0)


def test_fallback_count_increments_when_the_model_call_raises(monkeypatch):
    """Important 3 of the final review: the caught-exception path must count,
    not just log at debug, or a published H3 fallback total carries no
    evidence either way. Mirrors _FallbackTrackingMixin's contract for the
    classical predictors, applied here since TimesFMMultivariate does not
    use that mixin."""
    from planner_bench.predictors import multivariate

    class _Boom:
        def predict(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(multivariate, "_forecaster", lambda: _Boom())

    p = TimesFMMultivariate()
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)

    assert p.fallback_count == 0
    p.predict_next()
    assert p.fallback_count == 1
    p.predict_next()
    assert p.fallback_count == 2


def test_fallback_count_increments_when_a_forecast_value_is_not_finite(monkeypatch):
    """Same contract as above for the other degradation path: a non-finite
    model output must also count as a fallback, not just trigger the
    last-observation return."""
    from planner_bench.predictors import multivariate

    class _Fake:
        def predict(self, *args, **kwargs):
            class _Out:
                forecast = [[9.0], [float("inf")], [300.0]]

            return _Out()

    monkeypatch.setattr(multivariate, "_forecaster", lambda: _Fake())

    p = TimesFMMultivariate()
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)

    assert p.fallback_count == 0
    p.predict_next()
    assert p.fallback_count == 1


def test_fallback_count_starts_at_zero_and_does_not_increment_on_success(monkeypatch):
    from planner_bench.predictors import multivariate

    class _Fake:
        def predict(self, *args, **kwargs):
            class _Out:
                forecast = [[9.0], [3000.0], [300.0]]

            return _Out()

    monkeypatch.setattr(multivariate, "_forecaster", lambda: _Fake())

    p = TimesFMMultivariate()
    assert p.fallback_count == 0
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)
    p.predict_next()
    assert p.fallback_count == 0


def test_missing_extra_raises_instead_of_silently_falling_back(monkeypatch):
    """Mirrors tsfm.py's own invariant: a missing timesfm3 install is a
    configuration error, not a forecast that failed, and predict_next must
    propagate a clear, extra-naming error rather than silently degrading the
    whole H3 run to last-observation prediction."""
    from planner_bench.predictors import multivariate

    def raise_missing(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'timesfm3'")

    monkeypatch.setattr(multivariate, "_forecaster", raise_missing)

    p = TimesFMMultivariate()
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        p.predict_next()

    message = str(excinfo.value)
    assert "pip install" in message
    assert "planner-bench[timesfm]" in message


def test_falls_back_when_a_forecast_value_is_not_finite(monkeypatch):
    from planner_bench.predictors import multivariate

    class _Fake:
        def predict(self, *args, **kwargs):
            class _Out:
                forecast = [[9.0], [float("inf")], [300.0]]

            return _Out()

    monkeypatch.setattr(multivariate, "_forecaster", lambda: _Fake())

    p = TimesFMMultivariate()
    for i in range(1, 10):
        p.add_observation(rate=float(i), isl=2000.0, osl=200.0)

    assert p.predict_next() == (9.0, 2000.0, 200.0)
