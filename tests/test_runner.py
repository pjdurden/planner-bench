import pytest
from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench import runner
from planner_bench.predictors import BasePredictor
from planner_bench.runner import (
    RunConfig,
    evaluate,
    forecast_series,
    run,
    sweep_headroom,
)
from planner_bench.traces.synthetic import step_burst
from planner_bench.types import IntervalSeries

ENGINE = EngineProfile(20000.0, 0.010, 0.02, 256)
TARGETS = SlaTargets(0.5, 0.05)
SERIES = step_burst(n_intervals=40)


def _cfg(name, headroom=1.0):
    return RunConfig(predictor=name, engine=ENGINE, targets=TARGETS, headroom=headroom)


def test_run_scores_only_the_post_warmup_intervals():
    m = run(SERIES, _cfg("constant"))
    assert m.n_intervals == len(SERIES) - 5


def test_run_is_deterministic():
    assert run(SERIES, _cfg("constant")).to_dict() == run(SERIES, _cfg("constant")).to_dict()


def test_oracle_weakly_dominates_constant_on_a_burst():
    """The invariant that catches a broken harness.

    Perfect foresight cannot be worse than last-value on both axes at once.
    """
    oracle = run(SERIES, _cfg("oracle"))
    constant = run(SERIES, _cfg("constant"))
    assert oracle.slo_violation_rate <= constant.slo_violation_rate + 1e-9
    assert oracle.gpu_hours <= constant.gpu_hours + 1e-9


def test_constant_misses_the_burst_onset():
    """A last-value predictor must under-provision the interval a burst starts."""
    assert run(SERIES, _cfg("constant")).intervals_under >= 1


def test_oracle_never_violates_on_a_step_burst():
    assert run(SERIES, _cfg("oracle")).slo_violation_rate == pytest.approx(0.0)


def test_more_headroom_trades_gpu_hours_for_fewer_violations():
    lean = run(SERIES, _cfg("constant", headroom=1.0))
    padded = run(SERIES, _cfg("constant", headroom=3.0))
    assert padded.gpu_hours > lean.gpu_hours
    assert padded.slo_violation_rate <= lean.slo_violation_rate


def test_sweep_headroom_finds_the_cheapest_setting_meeting_the_target():
    # The grid has to reach past 8.0. The burst is ten times the base rate, so a
    # last-value forecast of 2.0 rps only buys the third prefill engine that a
    # rate of 20.0 rps actually needs once ceil(2 * h / 8) >= 3, meaning h > 8.
    # Every point at or below 5.0 sits at a violation rate of 0.125, so a grid
    # that stopped at 5.0 could not tell a working sweep from a broken one.
    # 12.0 is included so the answer is not merely the largest grid point.
    grid = [1.0, 1.5, 2.0, 3.0, 5.0, 9.0, 12.0]
    headroom, metrics = sweep_headroom(
        SERIES, _cfg("constant"), target_violation_rate=0.01, grid=grid,
    )
    assert metrics.slo_violation_rate <= 0.01
    assert headroom in grid
    assert headroom == 9.0  # the cheapest point that meets it, not the largest


def test_sweep_returns_the_largest_grid_point_when_the_target_is_unreachable():
    headroom, _ = sweep_headroom(
        SERIES, _cfg("constant"), target_violation_rate=-1.0, grid=[1.0, 2.0],
    )
    assert headroom == 2.0


# The split of the loop into forecast_series and evaluate, and the
# over-provisioning counterfactual the runner feeds to summarise.


@pytest.mark.parametrize("headroom", [1.0, 2.0, 5.0])
def test_split_loop_matches_the_single_pass_loop(headroom):
    """evaluate over precomputed forecasts is the same run as run() itself.

    This is what makes the sweep's one-forecast-many-evaluations shortcut sound:
    headroom is applied by the policy, after the forecast exists.
    """
    cfg = _cfg("constant", headroom=headroom)
    forecasts = forecast_series(SERIES, cfg.predictor, cfg.warmup)
    assert evaluate(SERIES, forecasts, cfg).to_dict() == run(SERIES, cfg).to_dict()


def test_forecast_series_covers_every_interval_including_warmup():
    forecasts = forecast_series(SERIES, "constant", warmup=5)
    assert len(forecasts) == len(SERIES)
    # Index i is the forecast of interval i, so last-value lines up one behind.
    # Asserted at the burst onset, index 20, because that is the only place a
    # shift of any size is visible: everywhere inside the flat base region every
    # rate is 2.0 and a misaligned forecast would look identical.
    assert forecasts[20].rate == SERIES.request_rate[19]
    assert forecasts[20].rate != SERIES.request_rate[20]
    # Those two catch a forecast that leaked the present, but not one that lags
    # by a further interval: forecasts[19] and forecasts[20] are both 2.0. Index
    # 21 is the first forecast that carries the burst, so it is the one that
    # pins the other direction.
    assert forecasts[21].rate == SERIES.request_rate[20]


def test_oracle_forecast_is_the_next_interval_exactly():
    forecasts = forecast_series(SERIES, "oracle", warmup=5)
    assert [f.rate for f in forecasts] == SERIES.request_rate


def test_sweep_forecasts_once_per_predictor(monkeypatch):
    """The whole point of the split: a six point grid must not fit six times.

    sweep_headroom delegates to sweep_headroom_with_counts, which calls
    forecast_series_with_counts directly (not forecast_series) so that a
    caller wanting the fallback total never forecasts the series twice. That
    is what this counts.
    """
    calls = []
    real = runner.forecast_series_with_counts

    def counting(series, predictor, warmup, policy="point", quantile_level=0.9):
        calls.append(predictor)
        return real(series, predictor, warmup, policy, quantile_level)

    monkeypatch.setattr(runner, "forecast_series_with_counts", counting)
    runner.sweep_headroom(
        SERIES, _cfg("constant"), target_violation_rate=0.01,
        grid=[1.0, 1.5, 2.0, 3.0, 5.0, 9.0],
    )
    assert calls == ["constant"]


def test_forecast_series_is_transparent_over_forecast_series_with_counts():
    """forecast_series must still return exactly what it returned before the split."""
    forecasts, _ = runner.forecast_series_with_counts(SERIES, "constant", warmup=5)
    assert forecast_series(SERIES, "constant", warmup=5) == forecasts


def test_sweep_headroom_is_transparent_over_sweep_headroom_with_counts():
    """sweep_headroom must still return exactly what it returned before the split."""
    grid = [1.0, 1.5, 2.0, 3.0, 5.0, 9.0]
    headroom, metrics, _ = runner.sweep_headroom_with_counts(
        SERIES, _cfg("constant"), target_violation_rate=0.01, grid=grid,
    )
    assert sweep_headroom(SERIES, _cfg("constant"), target_violation_rate=0.01, grid=grid) == (
        headroom, metrics,
    )


def test_intervals_over_is_reported_against_the_true_requirement():
    """The counterfactual is what the policy needed, so the oracle never overshoots."""
    assert run(SERIES, _cfg("oracle")).intervals_over == 0
    # Padding a last-value predictor by 5x does overshoot, on the intervals where
    # it is still carrying the burst's rate forward into a quiet interval.
    assert run(SERIES, _cfg("constant", headroom=5.0)).intervals_over > 0


def test_counterfactual_ignores_the_runs_configured_headroom():
    """What was needed is a property of the workload, not of the sweep point."""
    lean = run(SERIES, _cfg("oracle", headroom=1.0))
    padded = run(SERIES, _cfg("oracle", headroom=2.5))
    # At headroom 1.0 the oracle provisions exactly the requirement. If the
    # counterfactual tracked the configured headroom, 2.5x would still look
    # exactly-sized rather than over-provisioned.
    assert lean.intervals_over == 0
    assert padded.intervals_over > 0


def test_intervals_over_is_none_when_the_true_requirement_is_undefined():
    """An unmeetable interval must not be given a fabricated requirement."""
    n = 12
    # The engine prefills 20000 tok/s, so a 40000 token input takes 2.0 s and can
    # never meet a 0.5 s TTFT target however many engines are provisioned. Only
    # the final interval is affected, so the forecast the policy actually acts on
    # stays feasible and the run still completes.
    series = IntervalSeries(
        name="unmeetable-tail",
        interval_s=180.0,
        request_rate=[2.0] * n,
        isl=[2000.0] * (n - 1) + [40000.0],
        osl=[200.0] * n,
    )
    metrics = run(series, _cfg("constant"))
    assert metrics.intervals_over is None
    assert metrics.n_intervals == n - 5


def test_warmup_must_leave_something_to_score():
    with pytest.raises(ValueError, match="no intervals to score"):
        run(SERIES, RunConfig(
            predictor="constant", engine=ENGINE, targets=TARGETS, warmup=len(SERIES),
        ))


def test_evaluate_rejects_a_forecast_list_of_the_wrong_length():
    forecasts = forecast_series(SERIES, "constant", warmup=5)
    with pytest.raises(ValueError, match="same length"):
        evaluate(SERIES, forecasts[:-1], _cfg("constant"))


def test_sweep_rejects_an_empty_grid():
    with pytest.raises(ValueError, match="grid must not be empty"):
        sweep_headroom(SERIES, _cfg("constant"), target_violation_rate=0.5, grid=[])


def test_oracle_run_is_deterministic_across_repeats():
    """set_future resets the instance, so a second run cannot inherit the first."""
    assert run(SERIES, _cfg("oracle")).to_dict() == run(SERIES, _cfg("oracle")).to_dict()


def test_warmup_zero_is_rejected():
    """Interval 0's forecast is its own ground truth, so it must not be scored."""
    with pytest.raises(ValueError, match="warmup must be at least 1"):
        run(SERIES, RunConfig(
            predictor="constant", engine=ENGINE, targets=TARGETS, warmup=0,
        ))


def _unmeetable_forecast_series(n=12, spike_at=6):
    """A trace whose isl spike makes the *next* interval's forecast unmeetable.

    The engine prefills 20000 tok/s, so a 40000 token input needs 2.0 s of
    prefill and cannot meet a 0.5 s TTFT target at any worker count. Putting the
    spike mid-trace means a last-value predictor carries it into the following
    interval, which is where the policy actually has to act on an infeasible
    forecast.
    """
    isl = [2000.0] * n
    isl[spike_at] = 40000.0
    return IntervalSeries(
        name="unmeetable-spike",
        interval_s=180.0,
        request_rate=[2.0] * n,
        isl=isl,
        osl=[200.0] * n,
    )


def test_an_infeasible_forecast_does_not_abort_the_run():
    series = _unmeetable_forecast_series()
    metrics = run(series, _cfg("constant"))
    assert metrics.n_intervals == len(series) - 5


def test_infeasible_intervals_are_counted_separately():
    series = _unmeetable_forecast_series()
    metrics = run(series, _cfg("constant"))
    # Interval 6 has the isl spike; a last-value predictor forecasts it for
    # interval 7, which is the interval the policy cannot provision.
    assert metrics.intervals_infeasible == 1


def test_an_infeasible_interval_is_still_marked_violated():
    """The simulator decides, on the same arithmetic it uses everywhere.

    Asserted on a trace that is unmeetable throughout, so that forecast
    infeasibility and actual infeasibility coincide on every scored interval.
    That is the only configuration in which "the infeasible interval violates"
    is a claim about the same interval; see the separation test below.
    """
    n = 12
    series = IntervalSeries(
        name="all-unmeetable",
        interval_s=180.0,
        request_rate=[2.0] * n,
        isl=[40000.0] * n,
        osl=[200.0] * n,
    )
    metrics = run(series, _cfg("constant"))
    assert metrics.n_intervals == n - 5
    # Every scored interval is infeasible, and every one of them is violated.
    assert metrics.intervals_infeasible == n - 5
    assert metrics.intervals_under == n - 5
    assert metrics.slo_violation_rate == pytest.approx(1.0)


def test_infeasible_is_not_the_same_counter_as_under_provisioned():
    """The guard fires on the forecast; the violation is decided by the truth.

    On the isolated spike the two land on different intervals. Index 6 has the
    real 40000 token input against a 2000 token forecast, so it is violated but
    perfectly provisionable. Index 7 carries that 40000 forward as its forecast,
    so it is infeasible to provision, yet its real load is 2000 tokens and it
    does not violate. One of each, and they are not the same interval, which is
    exactly why the two counters must not be folded together.
    """
    metrics = run(_unmeetable_forecast_series(), _cfg("constant"))
    assert metrics.intervals_infeasible == 1
    assert metrics.intervals_under == 1
    assert metrics.slo_violation_rate == pytest.approx(1.0 / 7.0)


def test_a_feasible_run_reports_no_infeasible_intervals():
    assert run(SERIES, _cfg("constant")).intervals_infeasible == 0
    assert run(SERIES, _cfg("oracle")).intervals_infeasible == 0


# --- Task 12: quantile policy wiring ---
#
# QuantilePolicy itself is unit-tested in test_quantile_policy.py. What has to
# be proven here, at the runner layer, is that selecting policy="quantile"
# actually causes predict_quantiles to be called and its output to reach
# Forecast.rate_quantiles. If it never does, every quantile-policy row would
# silently degrade to the point policy and H2 would report "no difference"
# for a reason that has nothing to do with the hypothesis it is meant to test.


class _FakeQuantilePredictor(BasePredictor):
    """Stands in for TimesFM/Chronos: has predict_quantiles, touches no real
    weights and no network. Its quantiles are deliberately far from its point
    forecast so a test can tell whether the runner used them."""

    def __init__(self) -> None:
        super().__init__(minimum_data_points=1)

    def predict_next(self) -> float:
        return self.get_last_value()

    def predict_quantiles(self, levels: list[float]) -> dict[float, float]:
        last = self.get_last_value()
        return {lvl: last + 1000.0 for lvl in levels}


def test_quantile_run_populates_rate_quantiles_for_a_predictor_that_supports_it(monkeypatch):
    monkeypatch.setattr(runner, "get_predictor", lambda name: _FakeQuantilePredictor)

    forecasts, _ = runner.forecast_series_with_counts(
        SERIES, "fake-quantile", warmup=5, policy="quantile", quantile_level=0.9,
    )
    # Interval 0 has no history to condition a prediction on, so it cannot
    # carry quantiles regardless of policy.
    assert forecasts[0].rate_quantiles is None
    scored = forecasts[1:]
    assert all(f.rate_quantiles is not None for f in scored)
    assert all(f.rate_quantiles[0.9] == pytest.approx(f.rate + 1000.0) for f in scored)


def test_point_policy_run_never_populates_rate_quantiles_even_for_a_capable_predictor(monkeypatch):
    """policy='point' must not call predict_quantiles at all, capable predictor or not."""
    monkeypatch.setattr(runner, "get_predictor", lambda name: _FakeQuantilePredictor)

    forecasts = runner.forecast_series(SERIES, "fake-quantile", warmup=5)
    assert all(f.rate_quantiles is None for f in forecasts)


def test_forecast_series_default_policy_matches_pre_quantile_behaviour():
    """forecast_series with no policy arguments must still return exactly what
    it returned before quantile wiring existed, since existing callers (run,
    sweep_headroom's predecessors) rely on that default."""
    forecasts_with_counts, _ = runner.forecast_series_with_counts(SERIES, "constant", warmup=5)
    assert forecast_series(SERIES, "constant", warmup=5) == forecasts_with_counts


def test_quantile_config_degrades_to_point_policy_for_a_predictor_without_quantiles():
    """The honest comparison: a predictor that cannot express uncertainty IS
    the point policy under policy='quantile', not a specially skipped row."""
    point = run(SERIES, _cfg("constant"))
    quantile = run(SERIES, RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS,
        policy="quantile", quantile_level=0.9,
    ))
    assert point.to_dict() == quantile.to_dict()


def test_quantile_config_provisions_more_when_the_predictors_quantile_is_wider(monkeypatch):
    """End-to-end proof that a populated quantile actually reaches provisioning,
    not just the Forecast object: the fake predictor's 0.9 quantile is 1000
    rps above its point forecast, so the quantile-policy run must need at
    least as many GPU-hours as the point-policy run on the same predictor."""
    monkeypatch.setattr(runner, "get_predictor", lambda name: _FakeQuantilePredictor)

    point = run(SERIES, RunConfig(
        predictor="fake-quantile", engine=ENGINE, targets=TARGETS, policy="point",
    ))
    quantile = run(SERIES, RunConfig(
        predictor="fake-quantile", engine=ENGINE, targets=TARGETS,
        policy="quantile", quantile_level=0.9,
    ))
    assert quantile.gpu_hours > point.gpu_hours


def test_sweep_headroom_with_counts_forwards_policy_and_quantile_level(monkeypatch):
    """The headroom sweep must not silently drop back to the point policy."""
    monkeypatch.setattr(runner, "get_predictor", lambda name: _FakeQuantilePredictor)

    cfg = RunConfig(
        predictor="fake-quantile", engine=ENGINE, targets=TARGETS,
        policy="quantile", quantile_level=0.9,
    )
    _, metrics, _ = runner.sweep_headroom_with_counts(
        SERIES, cfg, target_violation_rate=0.01, grid=[1.0],
    )
    point_metrics = run(SERIES, RunConfig(
        predictor="fake-quantile", engine=ENGINE, targets=TARGETS, policy="point",
    ))
    assert metrics.gpu_hours > point_metrics.gpu_hours


# --- Task 13: multivariate wiring (H3) ---
#
# TimesFMMultivariate itself is unit-tested in test_multivariate.py. What has
# to be proven here, at the runner layer, is that RunConfig(multivariate=True)
# actually routes through TimesFMMultivariate and reuses `evaluate` rather
# than a third copy of the interval loop, and that it obeys the same
# cold-start and warmup rules as the univariate path so H3 stays comparable
# to H1.


class _FakeMultivariate:
    """Stands in for TimesFMMultivariate: no real weights, no network.

    Forecasts a rate far above every channel's last observation, so a test
    can tell whether the runner actually used its output rather than falling
    back to last-value or ignoring it entirely.
    """

    def __init__(self) -> None:
        self.observations: list[tuple[float, float, float]] = []

    def add_observation(self, rate: float, isl: float, osl: float) -> None:
        self.observations.append((rate, isl, osl))

    def predict_next(self) -> tuple[float, float, float]:
        if not self.observations:
            return (0.0, 0.0, 0.0)
        rate, isl, osl = self.observations[-1]
        return (rate + 1000.0, isl, osl)


def test_multivariate_config_routes_through_timesfm_multivariate(monkeypatch):
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)

    cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True,
    )
    multi = run(SERIES, cfg)
    point = run(SERIES, RunConfig(predictor="constant", engine=ENGINE, targets=TARGETS))
    # The fake forecasts 1000 rps above last-value, which every constant-rate
    # predictor run would never do, so more GPU-hours proves the runner
    # actually used TimesFMMultivariate's output.
    assert multi.gpu_hours > point.gpu_hours


def test_multivariate_ignores_the_configured_predictor_name(monkeypatch):
    """H3 forecasts jointly regardless of `predictor`; a config left at its
    default 'constant' must still route through TimesFMMultivariate, not
    silently fall back to the univariate constant predictor."""
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)

    cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True,
    )
    metrics = run(SERIES, cfg)
    baseline = run(SERIES, RunConfig(predictor="constant", engine=ENGINE, targets=TARGETS))
    assert metrics.gpu_hours != baseline.gpu_hours


def test_multivariate_reuses_evaluate_rather_than_a_third_loop(monkeypatch):
    """The whole point of the split elsewhere in this module: a multivariate
    run must call the same `evaluate` as the univariate path, not a bespoke
    copy of provision/simulate/score."""
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)

    calls = []
    real_evaluate = runner.evaluate

    def counting(series, forecasts, config):
        calls.append((series, forecasts, config))
        return real_evaluate(series, forecasts, config)

    monkeypatch.setattr(runner, "evaluate", counting)
    cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True,
    )
    run(SERIES, cfg)
    assert len(calls) == 1
    assert len(calls[0][1]) == len(SERIES)


def test_multivariate_forecast_before_any_observation_is_the_intervals_own_truth(monkeypatch):
    """Interval 0 has no history, exactly like the univariate path: its
    forecast is its own ground truth rather than TimesFMMultivariate's
    before-any-observation zero fallback."""
    from planner_bench.predictors import multivariate

    seen_first_forecast = {}

    class _RecordingMultivariate(_FakeMultivariate):
        def predict_next(self):
            out = super().predict_next()
            seen_first_forecast.setdefault("value", out)
            return out

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _RecordingMultivariate)
    cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True,
    )
    run(SERIES, cfg)

    # predict_next is first called for interval 1 (after interval 0's actual
    # is added as one observation), never for interval 0 itself, so it is
    # never asked to forecast from zero observations here.
    assert seen_first_forecast["value"] != (0.0, 0.0, 0.0)


def test_multivariate_forecast_feeds_only_the_previous_intervals_actuals(monkeypatch):
    """Same no-lookahead invariant as forecast_series
    (test_forecast_series_covers_every_interval_including_warmup): interval
    i's forecast must be built only from data up to and including interval
    i-1, never from its own or a later interval's actual load.

    TimesFMMultivariate's own cold-start rule (fall back to the last
    observation; zeros before any observation) is unit-tested directly in
    test_multivariate.py against a mocked loader. Exercising that same
    cold-start path here through the real class would cross
    minimum_data_points partway through this 40-interval series and reach
    the real model (network), which is what _FakeMultivariate avoids while
    still proving the runner wires observations in the right order.
    """
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)
    cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True,
    )

    forecasts = []
    real_evaluate = runner.evaluate

    def capturing_evaluate(series, fc, config):
        forecasts.extend(fc)
        return real_evaluate(series, fc, config)

    monkeypatch.setattr(runner, "evaluate", capturing_evaluate)
    run(SERIES, cfg)

    # _FakeMultivariate.predict_next returns last_observation.rate + 1000, so
    # forecasts[i].rate - 1000 must equal series.request_rate[i-1] for every
    # scored i: the forecast for each interval is built from the interval
    # right before it.
    for i in range(1, len(SERIES)):
        assert forecasts[i].rate == pytest.approx(SERIES.request_rate[i - 1] + 1000.0)


def test_multivariate_respects_warmup_validation():
    with pytest.raises(ValueError, match="no intervals to score"):
        run(SERIES, RunConfig(
            predictor="constant", engine=ENGINE, targets=TARGETS,
            multivariate=True, warmup=len(SERIES),
        ))


def test_multivariate_with_quantile_policy_is_rejected_at_construction():
    """Important 4 of the final review: forecast_multivariate_with_counts
    never populates Forecast.rate_quantiles, so QuantilePolicy would
    silently fall back to the point rate while the run is still labelled
    "quantile". RunConfig must refuse the combination outright rather than
    let it through to produce a mislabelled result."""
    with pytest.raises(ValueError, match="multivariate=True, policy='quantile'"):
        RunConfig(
            predictor="constant", engine=ENGINE, targets=TARGETS,
            multivariate=True, policy="quantile",
        )


def test_multivariate_with_point_policy_is_still_allowed():
    # Sanity check the guard is specific to policy="quantile", not multivariate itself.
    RunConfig(predictor="constant", engine=ENGINE, targets=TARGETS,
              multivariate=True, policy="point")


# --- Coordinator fix: sweep_headroom must not silently drop multivariate ---
#
# sweep_headroom_with_counts called forecast_series_with_counts(series,
# config.predictor, ...) unconditionally, with no check on
# config.multivariate. A multivariate config passed to the sweep therefore
# produced ordinary univariate forecasts under an H3 label -- it never
# failed, it just quietly answered the wrong question, and the sweep is
# exactly the mechanism that matches GPU-hours at equal SLO, which is the
# only way H3's claim can be evaluated at all.


def test_sweep_with_multivariate_uses_the_multivariate_forecaster(monkeypatch):
    """Regression guard against the silent-univariate bug: a multivariate
    sweep and a univariate sweep of the *same* config, series and grid must
    not agree, because the multivariate path is driven by a fake forecaster
    that predicts 1000 rps above whatever the univariate 'constant'
    predictor would. If the dispatch on config.multivariate is removed, both
    calls fall through to forecast_series_with_counts and this test fails.
    """
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)

    multi_cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True,
    )
    uni_cfg = RunConfig(
        predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=False,
    )
    _, multi_metrics, _ = runner.sweep_headroom_with_counts(
        SERIES, multi_cfg, target_violation_rate=0.01, grid=[1.0],
    )
    _, uni_metrics, _ = runner.sweep_headroom_with_counts(
        SERIES, uni_cfg, target_violation_rate=0.01, grid=[1.0],
    )
    assert multi_metrics.gpu_hours != uni_metrics.gpu_hours


def test_multivariate_sweep_forecasts_once_per_predictor(monkeypatch):
    """Mirrors test_sweep_forecasts_once_per_predictor for the multivariate
    path: a six-point grid must still forecast exactly once, not once per
    grid point, or a headroom sweep would cost six times the model calls it
    needs to.
    """
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)

    calls = []
    real = runner.forecast_multivariate_with_counts

    def counting(series, warmup):
        calls.append(warmup)
        return real(series, warmup)

    monkeypatch.setattr(runner, "forecast_multivariate_with_counts", counting)
    cfg = RunConfig(predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True)
    runner.sweep_headroom_with_counts(
        SERIES, cfg, target_violation_rate=0.01,
        grid=[1.0, 1.5, 2.0, 3.0, 5.0, 9.0],
    )
    assert calls == [5]  # RunConfig's default warmup, called exactly once


def test_run_multivariate_matches_forecast_then_evaluate(monkeypatch):
    """Transparency check on the extraction: run() with multivariate=True
    must still be exactly forecast_multivariate_with_counts followed by
    evaluate, the same relationship the univariate path already has (see
    test_split_loop_matches_the_single_pass_loop)."""
    from planner_bench.predictors import multivariate

    monkeypatch.setattr(multivariate, "TimesFMMultivariate", _FakeMultivariate)

    cfg = RunConfig(predictor="constant", engine=ENGINE, targets=TARGETS, multivariate=True)
    forecasts, _ = runner.forecast_multivariate_with_counts(SERIES, cfg.warmup)
    assert evaluate(SERIES, forecasts, cfg).to_dict() == run(SERIES, cfg).to_dict()


@pytest.mark.parametrize("name", ["constant", "kalman", "arima"])
def test_forecasts_do_not_depend_on_the_current_or_later_intervals(name):
    """Leak check: rewrite the trace from interval k on, forecasts through k hold."""
    pytest.importorskip({"kalman": "filterpy", "arima": "pmdarima"}.get(name, "numpy"))
    k = 12
    rate = [10.0 + (i * 7) % 5 for i in range(20)]
    isl = [500.0 + 10 * ((i * 3) % 7) for i in range(20)]
    osl = [200.0 + 5 * ((i * 5) % 6) for i in range(20)]
    a = IntervalSeries("a", 180.0, rate, isl, osl)
    b = IntervalSeries("b", 180.0, *(v[:k] + [x * 9 for x in v[k:]] for v in (rate, isl, osl)))
    assert forecast_series(a, name, 5)[:k + 1] == forecast_series(b, name, 5)[:k + 1]
