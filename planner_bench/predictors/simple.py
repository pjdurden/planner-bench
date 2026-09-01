"""Reference predictors that bracket the benchmark.

``constant`` is the do-nothing baseline. ``oracle`` has perfect foresight of the
next interval and is the upper bound on what any forecaster can achieve. The gap
between them is the total headroom available to forecasting on a workload.
"""

from __future__ import annotations

from planner_bench.predictors.vendored_base import BasePredictor


class ConstantPredictor(BasePredictor):
    """Predict the next value to equal the most recent one."""

    def __init__(self) -> None:
        super().__init__(minimum_data_points=1)

    def predict_next(self) -> float:
        return self.get_last_value()


class OraclePredictor(BasePredictor):
    """Perfect foresight. Not a forecaster; an upper bound.

    ``set_future`` is called by the runner before the loop starts. The predictor
    returns the actual value of the interval it is being asked about, tracked by
    how many data points it has consumed.
    """

    def __init__(self) -> None:
        super().__init__(minimum_data_points=1)
        self._future: list[float] = []
        self._consumed = 0

    def set_future(self, values: list[float]) -> None:
        # Restore full instance state, not just the oracle's own fields: a caller
        # that reuses an instance across runs must get a clean predictor, or the
        # inherited data_buffer and idle-skip state would leak from the prior run.
        self._future = list(values)
        self._consumed = 0
        self.data_buffer = []
        self._seen_nonzero_since_idle_reset = False

    def add_data_point(self, value: float) -> None:
        super().add_data_point(value)
        # Counts intervals consumed, not buffer length: the base class skips leading
        # zeros, and desyncing from the interval index would break the lookup below.
        self._consumed += 1

    def predict_next(self) -> float:
        # After consuming interval k-1, the runner asks about interval k.
        idx = self._consumed
        if 0 <= idx < len(self._future):
            return self._future[idx]
        return self.get_last_value()
