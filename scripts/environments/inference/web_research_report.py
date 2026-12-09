#!/usr/bin/env python
"""Summarize ``web_research`` eval trajectories into a base-vs-tuned table: accuracy, grounded rate, fabricated
citations, tool calls and tokens per answer, judge-panel scores and White Circle flag rates, averaged over seeds.

    python scripts/environments/inference/web_research_report.py \\
        --run base=data/web-research/eval/base-s1.jsonl,data/web-research/eval/base-s2.jsonl \\
        --run tuned=data/web-research/eval/tuned-s1.jsonl,data/web-research/eval/tuned-s2.jsonl \\
        --output data/web-research/eval/heldout.json --fill WRITEUP.md --table heldout
"""

import argparse
import json
from pathlib import Path

from halo.entrypoints.web_research_traces import fill_markdown, render_table, summarize_runs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Base-vs-tuned table from web_research eval trajectories.")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="<name>=<trajectory file>[,<file>...], one file per seed; repeatable, rows keep this order.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write the summary as JSON here.")
    parser.add_argument("--fill", type=Path, default=None, help="Markdown file whose results block to replace.")
    parser.add_argument("--table", default=None, help="Block name in --fill: <!-- results:<table> -->.")
    args = parser.parse_args(argv)
    if (args.fill is None) != (args.table is None):
        parser.error("--fill and --table go together")
    if any("=" not in run for run in args.run):
        parser.error("each --run is <name>=<file>[,<file>...]")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runs = {name: paths.split(",") for name, paths in (run.split("=", 1) for run in args.run)}
    report = summarize_runs(runs)
    table = render_table(report)
    print(table)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.fill:
        fill_markdown(args.fill, args.table, table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
