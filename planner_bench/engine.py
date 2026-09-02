"""Closed-form capacity model for a single serving engine (one GPU worker).

Mirrors the structure of NVIDIA Dynamo's planner performance model:
prefill capacity is bounded by a TTFT target, decode capacity is derived from a
batch size that meets an ITL target via Little's law. See
``components/src/dynamo/planner/core/perf_model/{prefill,decode}.py`` upstream.

This is an analytic approximation, not a simulation of a real engine. See the
``## Known limitations`` section of the README.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineProfile:
    """Capacity of one engine.

    prefill_tokens_per_s:    sustained prefill throughput of one engine
    decode_iter_s_at_batch1: decode iteration wall time at batch size 1
    batch_slowdown_alpha:    per-extra-sequence slowdown of a decode iteration
    max_batch_size:          engine concurrency limit (Dynamo's max_num_seqs)
    """

    prefill_tokens_per_s: float
    decode_iter_s_at_batch1: float
    batch_slowdown_alpha: float
    max_batch_size: int

    def __post_init__(self) -> None:
        if self.prefill_tokens_per_s <= 0:
            raise ValueError("prefill_tokens_per_s must be positive")
        if self.decode_iter_s_at_batch1 <= 0:
            raise ValueError("decode_iter_s_at_batch1 must be positive")
        if self.batch_slowdown_alpha < 0:
            raise ValueError("batch_slowdown_alpha must be non-negative")
        if self.batch_slowdown_alpha >= 1:
            raise ValueError(
                "batch_slowdown_alpha must be < 1: the simulator's closed-form "
                "decode solve is b* = A*(1-alpha)/(1-B), which requires alpha < 1; "
                "at or above 1 it yields a negative batch that silently clamps to 1"
            )
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")

    def prefill_service_time_s(self, isl: float) -> float:
        """Time to prefill one request of ``isl`` tokens on an idle engine."""
        return isl / self.prefill_tokens_per_s

    def prefill_rps(self, isl: float, ttft_sla_s: float) -> float:
        """Requests per second one prefill engine sustains within the TTFT target.

        Treats the engine as M/M/1. With service time S, waiting time under
        utilisation rho is ``rho * S / (1 - rho)``. Allowing at most
        ``W = ttft_sla - S`` of waiting gives ``rho = W / (S + W)`` and a
        sustainable rate of ``rho / S``.
        """
        s = self.prefill_service_time_s(isl)
        if s <= 0:
            return 0.0
        w = ttft_sla_s - s
        if w <= 0:
            return 0.0  # cannot meet the target even with zero queueing
        rho = w / (s + w)
        return rho / s

    def iter_time_s(self, batch: int) -> float:
        """Decode iteration wall time at a given batch size."""
        if batch <= 0:
            return self.decode_iter_s_at_batch1
        return self.decode_iter_s_at_batch1 * (1.0 + self.batch_slowdown_alpha * (batch - 1))

    def max_batch_within_itl(self, itl_sla_s: float) -> int:
        """Largest decode batch whose iteration time still meets the ITL target."""
        if self.iter_time_s(1) > itl_sla_s:
            return 0
        if self.batch_slowdown_alpha <= 0:
            return self.max_batch_size
        limit = 1 + int(
            (itl_sla_s / self.decode_iter_s_at_batch1 - 1.0) / self.batch_slowdown_alpha
        )
        return max(0, min(limit, self.max_batch_size))

    def decode_rps(self, osl: float, itl_sla_s: float) -> float:
        """Requests per second one decode engine sustains within the ITL target.

        Little's law, matching Dynamo's ``find_best_engine_decode_rps``:
        ``engine_rps = best_batch_size / (osl * wall_time_per_iter)``.
        """
        b = self.max_batch_within_itl(itl_sla_s)
        if b <= 0 or osl <= 0:
            return 0.0
        return b / (osl * self.iter_time_s(b))
