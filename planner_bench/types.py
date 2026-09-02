"""Shared dataclasses. Kept free of logic so every other module can import them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntervalSeries:
    """A trace binned to fixed intervals.

    All three lists have the same length. Index i covers the interval starting
    at ``i * interval_s`` seconds from the start of the trace.
    """

    name: str
    interval_s: float
    request_rate: list[float]   # requests per second during the interval
    isl: list[float]            # mean input sequence length during the interval
    osl: list[float]            # mean output sequence length during the interval

    def __len__(self) -> int:
        return len(self.request_rate)

    def __post_init__(self) -> None:
        if not (len(self.request_rate) == len(self.isl) == len(self.osl)):
            raise ValueError("request_rate, isl and osl must be the same length")
        if self.interval_s <= 0:
            raise ValueError("interval_s must be positive")


@dataclass(frozen=True)
class Forecast:
    """What a predictor produced for one interval.

    ``rate_quantiles`` maps quantile level to predicted request rate. It is empty
    for predictors that cannot express uncertainty, which is the point of H2.
    """

    rate: float
    isl: float
    osl: float
    rate_quantiles: dict[float, float] | None = None


@dataclass(frozen=True)
class Provision:
    n_prefill: int
    n_decode: int

    @property
    def total_workers(self) -> int:
        return self.n_prefill + self.n_decode


@dataclass(frozen=True)
class IntervalResult:
    index: int
    provision: Provision
    achieved_ttft_s: float
    achieved_itl_s: float
    ttft_violated: bool
    itl_violated: bool
    requests: float          # requests that arrived during the interval
    gpu_seconds: float

    @property
    def violated(self) -> bool:
        return self.ttft_violated or self.itl_violated
