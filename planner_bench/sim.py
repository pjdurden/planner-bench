"""Analytic serving model.

Given the capacity that was provisioned and the load that actually arrived,
report achieved TTFT, achieved ITL and GPU-seconds burned. The simulator always
sees ground truth; predictors never do.

This is an approximation, not an engine simulator. Only relative comparisons
between predictors under the same model are meaningful. See the fidelity section
of the README.
"""

from __future__ import annotations

from dataclasses import dataclass

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.types import IntervalResult, Provision

# Utilisation is capped just below 1.0 so an overloaded interval reports a large
# finite latency instead of infinity. It is still counted as a violation.
_MAX_RHO = 0.999


@dataclass(frozen=True)
class Simulator:
    engine: EngineProfile
    targets: SlaTargets

    def _achieved_ttft(self, n_prefill: int, rate: float, isl: float) -> float:
        """M/M/1 per engine, arrivals split evenly across the prefill pool."""
        s = self.engine.prefill_service_time_s(isl)
        if n_prefill <= 0:
            return float(self.targets.ttft_s * 1e6)
        per_engine_rate = rate / n_prefill
        rho = min(per_engine_rate * s, _MAX_RHO)
        wait = rho * s / (1.0 - rho)
        return s + wait

    def _achieved_itl(self, n_decode: int, rate: float, osl: float) -> float:
        """Little's law inverted: the arrival rate implies a resident batch size."""
        if n_decode <= 0:
            return float(self.targets.itl_s * 1e6)
        # concurrency = rate * time_in_system; time_in_system = osl * iter_time.
        # Solve iteratively since iter_time depends on batch size.
        batch = 1.0
        for _ in range(50):
            iter_time = self.engine.iter_time_s(int(round(batch)))
            new_batch = (rate / n_decode) * osl * iter_time
            if abs(new_batch - batch) < 1e-9:
                batch = new_batch
                break
            batch = new_batch
            if batch > self.engine.max_batch_size * 1000:
                break   # diverging: the pool is far too small
        batch_i = max(1, int(round(batch)))
        return self.engine.iter_time_s(batch_i)

    def run_interval(
        self,
        index: int,
        provision: Provision,
        rate: float,
        isl: float,
        osl: float,
        interval_s: float,
    ) -> IntervalResult:
        ttft = self._achieved_ttft(provision.n_prefill, rate, isl)
        itl = self._achieved_itl(provision.n_decode, rate, osl)
        return IntervalResult(
            index=index,
            provision=provision,
            achieved_ttft_s=ttft,
            achieved_itl_s=itl,
            ttft_violated=ttft > self.targets.ttft_s,
            itl_violated=itl > self.targets.itl_s,
            requests=rate * interval_s,
            gpu_seconds=provision.total_workers * interval_s,
        )
