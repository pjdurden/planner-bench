import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, QuantilePolicy, SlaTargets
from planner_bench.types import Forecast

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)


def test_provisions_from_the_requested_quantile():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0,
                  rate_quantiles={0.5: 10.0, 0.9: 30.0})
    q = QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
    p = PointPolicy(ENGINE, TARGETS).provision(Forecast(30.0, 2000.0, 200.0))
    assert q == p


def test_falls_back_to_the_point_forecast_without_quantiles():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0, rate_quantiles=None)
    assert (QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
            == PointPolicy(ENGINE, TARGETS).provision(fc))


def test_uses_the_nearest_available_quantile():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0,
                  rate_quantiles={0.5: 10.0, 0.8: 25.0})
    q = QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
    assert q == PointPolicy(ENGINE, TARGETS).provision(Forecast(25.0, 2000.0, 200.0))


def test_a_higher_quantile_never_provisions_fewer_workers():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0,
                  rate_quantiles={0.5: 10.0, 0.9: 30.0})
    low = QuantilePolicy(ENGINE, TARGETS, level=0.5).provision(fc)
    high = QuantilePolicy(ENGINE, TARGETS, level=0.9).provision(fc)
    assert high.total_workers >= low.total_workers


def test_headroom_still_applies_on_top_of_the_quantile():
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0, rate_quantiles={0.9: 30.0})
    lean = QuantilePolicy(ENGINE, TARGETS, level=0.9, headroom=1.0).provision(fc)
    padded = QuantilePolicy(ENGINE, TARGETS, level=0.9, headroom=2.0).provision(fc)
    assert padded.total_workers > lean.total_workers
