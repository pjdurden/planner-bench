"""Command line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from planner_bench.engine import EngineProfile
from planner_bench.policy import SlaTargets
from planner_bench.predictors import available
from planner_bench.report import DEFAULT_MAX_INTERVALS, build_scoreboard, render_markdown
from planner_bench.traces.synthetic import step_burst

# Placeholder engine numbers, not calibrated against a public source. Task 14
# searched for a single citable source giving prefill throughput, decode
# iteration time at batch 1 and a batch slowdown coefficient for one model on
# one GPU (vLLM's performance posts and Dynamo's own profiler outputs were the
# two candidates) and did not find one that exposes all three as extractable
# numbers rather than image-only charts. See docs/CALIBRATION.md, open
# question 1, and the README's limitations section. Only relative comparisons
# under this one profile are meaningful either way.
DEFAULT_ENGINE = EngineProfile(
    prefill_tokens_per_s=20000.0,
    decode_iter_s_at_batch1=0.010,
    batch_slowdown_alpha=0.02,
    max_batch_size=256,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="planner-bench")
    ap.add_argument("--workload", default="synthetic", help="synthetic or a BurstGPT csv path")
    ap.add_argument("--predictors", nargs="+", default=["constant", "arima", "oracle"])
    ap.add_argument("--target-violation-rate", type=float, default=0.01)
    ap.add_argument("--grid", nargs="+", type=float, default=[1.0, 1.25, 1.5, 2.0, 3.0, 5.0])
    ap.add_argument("--out", type=Path, default=Path("scoreboard"))
    ap.add_argument("--list-predictors", action="store_true")
    ap.add_argument(
        "--max-intervals", type=int, default=DEFAULT_MAX_INTERVALS,
        help=(
            "cap the number of intervals scored. A full BurstGPT trace is "
            "roughly 29,000 intervals at Dynamo's 180 second cadence, which "
            "is not runnable on a laptop; this has no effect on the "
            "synthetic trace, which is only 40 intervals."
        ),
    )
    ap.add_argument("--policy", choices=["point", "quantile"], default="point")
    ap.add_argument("--quantile-level", type=float, default=0.9)
    args = ap.parse_args(argv)

    if args.list_predictors:
        print("\n".join(available()))
        return 0

    if args.workload == "synthetic":
        series = step_burst()
    else:
        from planner_bench.traces.burstgpt import load_burstgpt

        series = load_burstgpt(Path(args.workload), interval_s=180.0)

    board = build_scoreboard(
        series=series,
        predictors=args.predictors,
        engine=DEFAULT_ENGINE,
        targets=SlaTargets(),
        target_violation_rate=args.target_violation_rate,
        grid=args.grid,
        max_intervals=args.max_intervals,
        policy=args.policy,
        quantile_level=args.quantile_level,
    )
    args.out.with_suffix(".json").write_text(json.dumps(board, indent=2, sort_keys=True))
    md = render_markdown(board)
    args.out.with_suffix(".md").write_text(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
