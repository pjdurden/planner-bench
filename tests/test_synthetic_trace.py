from planner_bench.traces.synthetic import step_burst


def test_step_burst_has_the_requested_length():
    ts = step_burst(n_intervals=40)
    assert len(ts) == 40
    assert ts.interval_s == 180.0


def test_step_burst_is_flat_outside_the_burst():
    ts = step_burst(n_intervals=40, base_rate=2.0, burst_start=20, burst_len=5)
    assert ts.request_rate[:20] == [2.0] * 20
    assert ts.request_rate[25:] == [2.0] * 15


def test_step_burst_raises_the_rate_during_the_burst():
    ts = step_burst(base_rate=2.0, burst_rate=20.0, burst_start=20, burst_len=5)
    assert ts.request_rate[20:25] == [20.0] * 5


def test_step_burst_holds_isl_and_osl_constant():
    ts = step_burst(isl=2000.0, osl=200.0)
    assert set(ts.isl) == {2000.0}
    assert set(ts.osl) == {200.0}


def test_step_burst_is_deterministic():
    assert step_burst() == step_burst()
