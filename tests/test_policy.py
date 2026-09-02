import math
import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, SlaTargets
from planner_bench.types import Forecast

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(ttft_s=0.5, itl_s=0.05)


def test_provision_matches_ceil_of_rate_over_engine_capacity():
    pol = PointPolicy(ENGINE, TARGETS)
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0)
    p = pol.provision(fc)
    assert p.n_prefill == math.ceil(10.0 / ENGINE.prefill_rps(2000.0, 0.5))
    assert p.n_decode == math.ceil(10.0 / ENGINE.decode_rps(200.0, 0.05))


def test_headroom_scales_the_forecast_rate_up():
    base = PointPolicy(ENGINE, TARGETS, headroom=1.0).provision(
        Forecast(rate=50.0, isl=2000.0, osl=200.0))
    padded = PointPolicy(ENGINE, TARGETS, headroom=1.5).provision(
        Forecast(rate=50.0, isl=2000.0, osl=200.0))
    assert padded.n_prefill >= base.n_prefill
    assert padded.total_workers > base.total_workers


def test_zero_rate_still_provisions_the_minimum():
    pol = PointPolicy(ENGINE, TARGETS, min_workers=1)
    p = pol.provision(Forecast(rate=0.0, isl=2000.0, osl=200.0))
    assert p.n_prefill == 1 and p.n_decode == 1


def test_infeasible_isl_raises_rather_than_silently_underprovisioning():
    pol = PointPolicy(ENGINE, TARGETS)
    with pytest.raises(ValueError, match="cannot meet"):
        pol.provision(Forecast(rate=1.0, isl=40000.0, osl=200.0))


def test_zero_isl_provisions_the_floor_instead_of_raising():
    """A carried-forward zero (an empty trace interval) means no prefill work
    at all, not an unmeetable TTFT target. It must provision the floor."""
    pol = PointPolicy(ENGINE, TARGETS, min_workers=1)
    p = pol.provision(Forecast(rate=0.0, isl=0.0, osl=200.0))
    assert p.n_prefill == 1


def test_zero_osl_provisions_the_floor_instead_of_raising():
    pol = PointPolicy(ENGINE, TARGETS, min_workers=1)
    p = pol.provision(Forecast(rate=0.0, isl=2000.0, osl=0.0))
    assert p.n_decode == 1


def test_large_isl_still_raises_even_though_zero_isl_no_longer_does():
    """A positive but too-large sequence length is a genuinely unmeetable SLA,
    distinct from the zero-isl case above, and must still raise."""
    pol = PointPolicy(ENGINE, TARGETS)
    with pytest.raises(ValueError, match="cannot meet"):
        pol.provision(Forecast(rate=1.0, isl=40000.0, osl=200.0))


def test_longer_outputs_need_more_decode_workers():
    pol = PointPolicy(ENGINE, TARGETS)
    short = pol.provision(Forecast(rate=10.0, isl=2000.0, osl=200.0))
    long = pol.provision(Forecast(rate=10.0, isl=2000.0, osl=800.0))
    assert long.n_decode > short.n_decode
