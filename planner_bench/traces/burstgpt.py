"""Loader for the BurstGPT trace (CC-BY-4.0, github.com/HPMLL/BurstGPT).

Columns: Timestamp (seconds from the start of day 0), Session ID, Elapsed time,
Model, Request tokens, Response tokens, Total tokens, Log Type.

Request tokens is the input sequence length, Response tokens the output sequence
length, and binned Timestamp counts give the request rate.

Filtering by Model and Log Type yields several workloads with different
burstiness. They are always reported separately; pooling them would average away
the behaviour this benchmark exists to measure.

This loader returns the whole binned trace, however long it is. Deciding how
much of it to evaluate is a reporting-layer decision, handled by
``report._bounded``, not this module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from planner_bench.types import IntervalSeries

_DOWNLOAD_HINT = (
    "BurstGPT trace not found. Download BurstGPT_1.csv from "
    "https://github.com/HPMLL/BurstGPT (CC-BY-4.0) into data/cache/."
)


def load_burstgpt(
    path: Path,
    interval_s: float = 180.0,
    model: str | None = None,
    log_type: str | None = None,
) -> IntervalSeries:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(_DOWNLOAD_HINT)

    df = pd.read_csv(path)
    name_parts = [path.stem]
    if model is not None:
        df = df[df["Model"] == model]
        name_parts.append(model)
    if log_type is not None:
        df = df[df["Log Type"] == log_type]
        name_parts.append(log_type.replace(" ", "-"))
    if df.empty:
        raise ValueError(f"no rows left after filtering {path.name}")

    df = df.assign(_bin=(df["Timestamp"] // interval_s).astype(int))
    n_bins = int(df["_bin"].max()) + 1

    counts = df.groupby("_bin").size()
    isl_mean = df.groupby("_bin")["Request tokens"].mean()
    osl_mean = df.groupby("_bin")["Response tokens"].mean()

    rate, isl, osl = [], [], []
    last_isl, last_osl = float(isl_mean.iloc[0]), float(osl_mean.iloc[0])
    for b in range(n_bins):
        n = int(counts.get(b, 0))
        rate.append(n / interval_s)
        if n > 0:
            last_isl = float(isl_mean[b])
            last_osl = float(osl_mean[b])
        # An empty interval has no mean sequence length. Carrying the previous
        # value forward keeps the policy from sizing against a zero.
        isl.append(last_isl)
        osl.append(last_osl)

    return IntervalSeries(
        name="/".join(name_parts),
        interval_s=interval_s,
        request_rate=rate,
        isl=isl,
        osl=osl,
    )
