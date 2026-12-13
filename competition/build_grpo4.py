"""Stage-4 GRPO rows: the hard training rows on which the stage-2 model's eight draws disagree, hard families twice.

A group whose eight rewards are equal has zero advantage and the trainer drops it, so those rows only cost rollouts.
"""

# ruff: noqa: T201
import argparse
import collections
import json
import random
import statistics
from pathlib import Path

HARD_FAMILIES = {"multi_hop", "version_conflict", "distractor"}


def select(rows: list[dict], summaries: list[list[dict]]) -> list[dict]:
    """Rows with unequal rewards in any of the samples (each sample: eight draws per row it covers)."""
    varied = set()
    for summary in summaries:
        for entry in summary:
            if len(entry["draws"]) != 8:
                raise ValueError(f"expected 8 draws, got {len(entry['draws'])} for {entry['question']!r}")
            if statistics.pstdev(d["reward"] for d in entry["draws"]) > 0:
                varied.add(entry["question"])
    picked = []
    for row in rows:
        if row["question"] not in varied:
            continue
        picked += [row] * (2 if row["subfamily"] in HARD_FAMILIES else 1)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.train.read_text().splitlines()]
    summaries = [json.loads(path.read_text()) for path in args.summaries]
    picked = select(rows, summaries)
    random.Random(7).shuffle(picked)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in picked))
    solve = collections.defaultdict(list)
    for entry in summaries[0]:
        solve[entry["subfamily"]].append(sum(d["supported"] for d in entry["draws"]) / 8)
    for family, rates in sorted(solve.items()):
        kept = sum(row["subfamily"] == family for row in picked)
        mixed = sum(0 < r < 1 for r in rates)
        print(f"{family:17} rows={len(rates):4} solve@8={statistics.mean(rates):.3f} mixed={mixed:4} kept={kept:4}")
    print(f"total kept {len(picked)} ({len({r['question'] for r in picked})} unique) of {len(rows)}")


if __name__ == "__main__":
    main()
