import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, SlaTargets
from planner_bench.sim import Simulator
from planner_bench.types import Forecast, Provision

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(ttft_s=0.5, itl_s=0.05)
SIM = Simulator(ENGINE, TARGETS)


def test_gpu_seconds_is_workers_times_interval():
    r = SIM.run_interval(0, Provision(2, 3), rate=1.0, isl=2000, osl=200, interval_s=180.0)
    assert r.gpu_seconds == pytest.approx(5 * 180.0)


def test_requests_is_rate_times_interval():
    r = SIM.run_interval(0, Provision(2, 3), rate=4.0, isl=2000, osl=200, interval_s=180.0)
    assert r.requests == pytest.approx(720.0)


def test_exactly_right_provisioning_meets_both_slas():
    """Closed form: provision from the true load, then serve exactly that load."""
    fc = Forecast(rate=10.0, isl=2000.0, osl=200.0)
    prov = PointPolicy(ENGINE, TARGETS).provision(fc)
    r = SIM.run_interval(0, prov, rate=10.0, isl=2000.0, osl=200.0, interval_s=180.0)
    assert not r.ttft_violated
    assert not r.itl_violated


def test_severe_underprovisioning_violates_ttft():
    r = SIM.run_interval(0, Provision(1, 40), rate=50.0, isl=2000, osl=200, interval_s=180.0)
    assert r.ttft_violated


def test_severe_underprovisioning_violates_itl():
    r = SIM.run_interval(0, Provision(40, 1), rate=50.0, isl=2000, osl=200, interval_s=180.0)
    assert r.itl_violated


def test_overload_reports_finite_latency_rather_than_infinity():
    r = SIM.run_interval(0, Provision(1, 1), rate=1000.0, isl=2000, osl=200, interval_s=180.0)
    assert r.achieved_ttft_s == r.achieved_ttft_s        # not NaN
    assert r.achieved_ttft_s < float("inf")
    assert r.ttft_violated


def test_zero_load_meets_slas_and_reports_service_time():
    r = SIM.run_interval(0, Provision(1, 1), rate=0.0, isl=2000, osl=200, interval_s=180.0)
    assert not r.violated
    assert r.achieved_ttft_s == pytest.approx(ENGINE.prefill_service_time_s(2000))


def test_adding_workers_never_makes_latency_worse():
    small = SIM.run_interval(0, Provision(2, 2), rate=8.0, isl=2000, osl=200, interval_s=180.0)
    big = SIM.run_interval(0, Provision(8, 8), rate=8.0, isl=2000, osl=200, interval_s=180.0)
    assert big.achieved_ttft_s <= small.achieved_ttft_s
    assert big.achieved_itl_s <= small.achieved_itl_s
