"""Loader for the BurstGPT trace (CC-BY-4.0, github.com/HPMLL/BurstGPT).

Columns: Timestamp (seconds from the start of day 0), Model, Request tokens,
Response tokens, Total tokens, Log Type. Later release assets add two more
columns, Session ID and Elapsed time; this loader does not use either one, so
it works against both the six-column and eight-column releases.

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
    "BurstGPT trace not found. Download BurstGPT_without_fails_1.csv (the variant "
    "this benchmark's headline results use, with zero-token failed requests already "
    "filtered out; see docs/CALIBRATION.md, question 4) from "
    "https://github.com/HPMLL/BurstGPT (CC-BY-4.0) into data/cache/. The with-failures "
    "variant, BurstGPT_1.csv, is also available there if you specifically want it."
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
    # Seed at 0.0, not the first bin that happens to have data: a groupby mean
    # only exists for bins with requests, so seeding from it would backfill
    # any empty bins before the first real request with a later bin's mean,
    # leaking a future value into what is supposed to be past-only history.
    last_isl, last_osl = 0.0, 0.0
    for b in range(n_bins):
        n = int(counts.get(b, 0))
        rate.append(n / interval_s)
        if n > 0:
            last_isl = float(isl_mean[b])
            last_osl = float(osl_mean[b])
        # An empty interval has no mean sequence length. Before any request
        # has arrived, that is honestly 0.0. Once a populated bin has been
        # seen, an empty interval carries its sequence lengths forward
        # instead, keeping the policy from sizing against a zero mid-trace.
        isl.append(last_isl)
        osl.append(last_osl)

    return IntervalSeries(
        name="/".join(name_parts),
        interval_s=interval_s,
        request_rate=rate,
        isl=isl,
        osl=osl,
    )
