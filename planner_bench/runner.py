"""The interval loop that wires predictor, policy, simulator and scoring together.

For each interval i: feed the predictor interval i-1's actuals, ask for a
prediction of interval i, provision from that prediction, then simulate interval
i against its true load. The predictor never sees interval i before predicting it.

The loop is split in two on purpose. Forecasting is by far the expensive half
(a Prophet fit or a foundation-model call per interval per channel) and it does
not depend on headroom at all: headroom only scales the provisioning that
happens after a forecast exists. So ``forecast_series`` runs the predictors over
a trace once, and ``evaluate`` replays those forecasts through the policy, the
simulator and the scorer as many times as a headroom sweep needs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from planner_bench.engine import EngineProfile
from planner_bench.policy import PointPolicy, QuantilePolicy, SlaTargets
from planner_bench.predictors import get_predictor
from planner_bench.predictors.simple import OraclePredictor
from planner_bench.score import RunMetrics, summarise
from planner_bench.sim import Simulator
from planner_bench.types import Forecast, IntervalSeries, Provision


@dataclass(frozen=True)
class RunConfig:
    """One scoring run.

    ``warmup`` is the number of leading intervals that are simulated but not
    scored, so that every predictor is judged over the same window whatever
    history it needs. It must be at least 1: interval 0 has no history at all,
    so its forecast is interval 0's own ground truth, and scoring it would hand
    every predictor one free perfect interval.
    """

    predictor: str
    engine: EngineProfile
    targets: SlaTargets
    headroom: float = 1.0
    warmup: int = 5
    policy: str = "point"          # "point" or "quantile"
    quantile_level: float = 0.9
    # H3: forecast (rate, isl, osl) jointly with TimesFMMultivariate instead
    # of running three independent univariate predictors. When set, ``run``
    # ignores ``predictor`` (TimesFMMultivariate is used regardless) and
    # routes through ``_run_multivariate``, which still calls ``evaluate``
    # so ``policy`` and ``headroom`` behave exactly as they do elsewhere.
    # Kept off ``run`` alone (not ``sweep_headroom``): H3 is reported in its
    # own table, not folded into the H1/H2 sweeps.
    multivariate: bool = False

    def __post_init__(self) -> None:
        # forecast_multivariate_with_counts never populates
        # Forecast.rate_quantiles (there is no per-channel quantile call in
        # the joint TimesFMMultivariate path), so QuantilePolicy.provision
        # would silently fall through to the point rate while the run is
        # still labelled "quantile" -- the same shape of bug fixed in
        # sweep_headroom by c602bde one function over. Refuse the
        # combination outright rather than documenting the silent
        # degradation.
        if self.multivariate and self.policy == "quantile":
            raise ValueError(
                "RunConfig(multivariate=True, policy='quantile') is not "
                "supported: forecast_multivariate_with_counts never "
                "populates Forecast.rate_quantiles, so QuantilePolicy would "
                "silently degrade to the point rate while the run is still "
                "labelled 'quantile'. Use policy='point' for multivariate runs."
            )


def _check_warmup(series: IntervalSeries, warmup: int) -> None:
    if warmup < 1:
        raise ValueError(
            "warmup must be at least 1: the forecast for interval 0 is interval "
            "0's own ground truth, so scoring it would give every predictor a "
            "free perfect interval"
        )
    if warmup >= len(series):
        raise ValueError(
            f"warmup {warmup} leaves no intervals to score in a series of "
            f"length {len(series)}"
        )


def forecast_series_with_counts(
    series: IntervalSeries,
    predictor: str,
    warmup: int,
    policy: str = "point",
    quantile_level: float = 0.9,
) -> tuple[list[Forecast], int]:
    """Run one predictor over a whole trace; return its forecasts plus its fallback total.

    The returned list is the same length as the series, warmup intervals
    included, so index i of the result is always the forecast of interval i.
    ``warmup`` is validated here rather than used: the predictors are fed every
    interval regardless, and warmup only decides which intervals get scored.
    That is what makes the result reusable across headroom settings.

    The second element is the total number of exception-driven fallbacks
    (ARIMA, Kalman and Prophet each silently return the last observed value
    when their fit raises; see ``planner_bench.predictors.classical``) summed
    across the rate, isl and osl channel predictors. Predictors with no
    ``fallback_count`` attribute, such as constant and oracle, contribute
    zero. This is folded into the same pass rather than recomputed separately
    so that a caller wanting the count never has to forecast a series twice.

    ``policy`` and ``quantile_level`` decide whether ``Forecast.rate_quantiles``
    gets populated. Quantiles do not depend on headroom (only provisioning
    does), so, like the point forecast, they belong in this single forecasting
    pass rather than being recomputed per headroom-sweep point. This is the
    call that makes H2 honest: a headroom sweep run under policy="quantile"
    that never called predict_quantiles would silently degrade every row to
    the point policy.
    """
    _check_warmup(series, warmup)

    rate_p = get_predictor(predictor)()
    isl_p = get_predictor(predictor)()
    osl_p = get_predictor(predictor)()

    channels = (
        (rate_p, series.request_rate),
        (isl_p, series.isl),
        (osl_p, series.osl),
    )
    # The oracle is the one predictor that is handed the future on purpose.
    # set_future also resets the instance, so it has to happen before any
    # data point is added.
    for pred, values in channels:
        if isinstance(pred, OraclePredictor):
            pred.set_future(list(values))

    forecasts: list[Forecast] = []
    for i in range(len(series)):
        if i > 0:
            rate_p.add_data_point(series.request_rate[i - 1])
            isl_p.add_data_point(series.isl[i - 1])
            osl_p.add_data_point(series.osl[i - 1])

        rate = rate_p.predict_next() if i > 0 else series.request_rate[0]
        isl = isl_p.predict_next() if i > 0 else series.isl[0]
        osl = osl_p.predict_next() if i > 0 else series.osl[0]

        rate_quantiles = None
        if policy == "quantile" and i > 0 and hasattr(rate_p, "predict_quantiles"):
            rate_quantiles = rate_p.predict_quantiles([quantile_level])

        # A predictor that has seen nothing yet can return 0 for isl or osl, which
        # is not a meaningful sequence length. Fall back to the first observation.
        forecasts.append(
            Forecast(
                rate=rate,
                isl=isl if isl > 0 else series.isl[0],
                osl=osl if osl > 0 else series.osl[0],
                rate_quantiles=rate_quantiles,
            )
        )
    fallback_count = sum(getattr(pred, "fallback_count", 0) for pred, _ in channels)
    return forecasts, fallback_count


def forecast_series(
    series: IntervalSeries,
    predictor: str,
    warmup: int,
    policy: str = "point",
    quantile_level: float = 0.9,
) -> list[Forecast]:
    """Run one predictor over a whole trace and return one forecast per interval.

    A thin wrapper over ``forecast_series_with_counts`` that drops the
    fallback total, kept so existing callers that only want forecasts are
    unaffected by that function's addition.
    """
    return forecast_series_with_counts(series, predictor, warmup, policy, quantile_level)[0]


def _required_workers(
    series: IntervalSeries, engine: EngineProfile, targets: SlaTargets, warmup: int
) -> list[int] | None:
    """Workers the policy would have chosen with perfect knowledge of each interval.

    This is the over-provisioning counterfactual: the question is what was
    actually needed, so it is always evaluated at headroom 1.0 whatever the run
    is configured with. If any scored interval has a sequence length at which
    the SLA cannot be met at all, the requirement is undefined for that interval
    and the whole counterfactual is reported as unavailable rather than guessed.
    """
    policy = PointPolicy(engine, targets, headroom=1.0)
    needed: list[int] = []
    for i in range(warmup, len(series)):
        truth = Forecast(
            rate=series.request_rate[i], isl=series.isl[i], osl=series.osl[i]
        )
        try:
            needed.append(policy.provision(truth).total_workers)
        except ValueError:
            return None
    return needed


def evaluate(
    series: IntervalSeries, forecasts: list[Forecast], config: RunConfig
) -> RunMetrics:
    """Provision, simulate and score a trace against forecasts already produced."""
    _check_warmup(series, config.warmup)
    if len(forecasts) != len(series):
        raise ValueError("forecasts and series must be the same length")

    if config.policy == "quantile":
        prov_policy = QuantilePolicy(
            config.engine, config.targets,
            level=config.quantile_level, headroom=config.headroom,
        )
    else:
        prov_policy = PointPolicy(config.engine, config.targets, headroom=config.headroom)
    sim = Simulator(config.engine, config.targets)

    results, forecast_rates, actual_rates = [], [], []
    infeasible = 0
    for i in range(len(series)):
        try:
            provision = prov_policy.provision(forecasts[i])
        except ValueError:
            # The forecast's sequence length breaches the SLA on its own: one
            # request's sequence length already exceeds the TTFT target (the
            # prefill/ISL path) or the ITL target (the decode/OSL path), so no
            # worker count could meet it either way. That is a property to
            # record, not an error to abort a whole run over. Provision the
            # policy's own floor and let the simulator decide the violation
            # flags from the same arithmetic it applies everywhere else,
            # rather than hand-setting them here.
            provision = Provision(
                n_prefill=prov_policy.min_workers, n_decode=prov_policy.min_workers
            )
            if i >= config.warmup:
                infeasible += 1
        result = sim.run_interval(
            index=i,
            provision=provision,
            rate=series.request_rate[i],
            isl=series.isl[i],
            osl=series.osl[i],
            interval_s=series.interval_s,
        )
        if i >= config.warmup:
            results.append(result)
            forecast_rates.append(forecasts[i].rate)
            actual_rates.append(series.request_rate[i])

    return summarise(
        results,
        forecast_rates,
        actual_rates,
        required_workers=_required_workers(
            series, config.engine, config.targets, config.warmup
        ),
        intervals_infeasible=infeasible,
    )


def forecast_multivariate_with_counts(
    series: IntervalSeries, warmup: int
) -> tuple[list[Forecast], int]:
    """H3's forecasting pass: one joint TimesFMMultivariate forecast per
    interval instead of three independent univariate ones.

    Same shape and same contract as ``forecast_series_with_counts``: the
    returned list is the same length as the series, warmup intervals
    included, so index i is always interval i's forecast; interval 0
    forecasts itself since it has no history, and every later interval is
    fed only what came before it. That parallel shape is what lets
    ``sweep_headroom_with_counts`` forecast once and replay the result at
    every grid point for the multivariate path exactly as it already does
    for the univariate one, and what lets ``_run_multivariate`` stay a thin
    caller of this plus ``evaluate`` instead of a third copy of the
    provision/simulate/score loop.

    TimesFMMultivariate does not use ``_FallbackTrackingMixin`` (a single
    joint call does not have the per-channel shape that mixin tracks across
    three independent predictors), but it keeps its own ``fallback_count``
    incremented on the same two degradation paths: the model call raising,
    and the model returning a non-finite value. ``getattr(pred,
    "fallback_count", 0)`` below picks it up the same way the univariate
    path already does for ARIMA/Kalman/Prophet.
    """
    _check_warmup(series, warmup)
    from planner_bench.predictors.multivariate import TimesFMMultivariate

    pred = TimesFMMultivariate()
    forecasts: list[Forecast] = []
    for i in range(len(series)):
        if i > 0:
            pred.add_observation(
                series.request_rate[i - 1], series.isl[i - 1], series.osl[i - 1]
            )
            rate, isl, osl = pred.predict_next()
        else:
            rate, isl, osl = series.request_rate[0], series.isl[0], series.osl[0]

        # Same guard as forecast_series_with_counts: a cold multivariate
        # predictor can return 0 for isl/osl, which is not a meaningful
        # sequence length. Fall back to the first observation.
        forecasts.append(
            Forecast(
                rate=rate,
                isl=isl if isl > 0 else series.isl[0],
                osl=osl if osl > 0 else series.osl[0],
            )
        )

    fallback_count = getattr(pred, "fallback_count", 0)
    return forecasts, fallback_count


def _run_multivariate(series: IntervalSeries, config: RunConfig) -> RunMetrics:
    """H3: one joint forecast of (rate, isl, osl) instead of three independent ones.

    A thin wrapper over ``forecast_multivariate_with_counts`` plus the
    existing ``evaluate``, rather than re-deriving provisioning, simulation
    and scoring a third time. That is what keeps this path from drifting out
    of sync with the univariate one as the runner evolves.
    """
    forecasts, _ = forecast_multivariate_with_counts(series, config.warmup)
    return evaluate(series, forecasts, config)


def run(series: IntervalSeries, config: RunConfig) -> RunMetrics:
    """Score one predictor on one workload."""
    if config.multivariate:
        return _run_multivariate(series, config)
    forecasts = forecast_series(
        series, config.predictor, config.warmup, config.policy, config.quantile_level
    )
    return evaluate(series, forecasts, config)


def sweep_headroom_with_counts(
    series: IntervalSeries,
    config: RunConfig,
    target_violation_rate: float,
    grid: list[float],
) -> tuple[float, RunMetrics, int]:
    """Find the cheapest headroom whose violation rate meets the target.

    This is how GPU-hours are compared fairly: every predictor is first tuned to
    the same SLO violation rate, then their GPU-hours are compared. Comparing
    cost at unmatched SLO is meaningless. That comparison is exactly what H3
    needs and previously could not get: this used to call
    ``forecast_series_with_counts(series, config.predictor, ...)``
    unconditionally, so a multivariate config produced ordinary univariate
    forecasts under an H3 label instead of failing -- a published H3 result
    off this path would have been a univariate result wearing H3's name.
    ``config.multivariate`` now dispatches to the matching forecasting pass
    before the grid loop, same as ``run`` already does.

    The forecasts are produced once, via ``forecast_series_with_counts`` (or,
    for a multivariate config, ``forecast_multivariate_with_counts``), and
    replayed at every grid point. Headroom is applied by the policy, after the
    forecast, so this is the same answer the naive loop gives at a fraction of
    the predictor calls. The third element of the result is that single call's
    fallback total, carried through so a caller that wants it does not have to
    forecast the series a second time to get it.
    """
    if not grid:
        raise ValueError("grid must not be empty")

    if config.multivariate:
        forecasts, fallback_count = forecast_multivariate_with_counts(series, config.warmup)
    else:
        forecasts, fallback_count = forecast_series_with_counts(
            series, config.predictor, config.warmup, config.policy, config.quantile_level
        )

    best: tuple[float, RunMetrics] | None = None
    for h in sorted(grid):
        metrics = evaluate(series, forecasts, replace(config, headroom=h))
        if metrics.slo_violation_rate <= target_violation_rate:
            return h, metrics, fallback_count
        best = (h, metrics)
    assert best is not None, "grid must not be empty"
    return best[0], best[1], fallback_count


def sweep_headroom(
    series: IntervalSeries,
    config: RunConfig,
    target_violation_rate: float,
    grid: list[float],
) -> tuple[float, RunMetrics]:
    """Find the cheapest headroom whose violation rate meets the target.

    A thin wrapper over ``sweep_headroom_with_counts`` that drops the
    fallback total, kept so existing callers that only want the headroom and
    metrics are unaffected by that function's addition.
    """
    headroom, metrics, _ = sweep_headroom_with_counts(
        series, config, target_violation_rate, grid
    )
    return headroom, metrics
