"""GRPO rows for the s6a gamble: hard TRAIN rows whose eight s6a draws earn unequal rewards under the
abstention-neutral reward (an abstention on an answerable row priced like a wrong answer), multi-hop, version-conflict
and distractor rows doubled, and the rows without a success of three or more tool calls capped (Re:Max) so that rows
with one make up at least ``--min-deep`` of the weighted set. Prints the abstain rate s6a's draws show on that set: the
collapse guard's baseline."""

# ruff: noqa: T201
import argparse
import collections
import json
import random
import statistics
from pathlib import Path

DOUBLED = {"multi_hop", "version_conflict", "distractor"}


def rescored(draw: dict, answerable: bool, penalty: float) -> float:
    return draw["reward"] - (penalty if answerable and draw["abstained"] else 0.0)


def select(rows: list[dict], summary: list[dict], penalty: float, min_deep: float, seed: int = 7) -> list[dict]:
    by_question = {row["question"]: row for row in rows}
    deep, shallow = [], []
    for entry in summary:
        row, draws = by_question[entry["question"]], entry["draws"]
        if len(draws) != 8:
            raise ValueError(f"expected 8 draws, got {len(draws)} for {entry['question']!r}")
        answerable = row["answer"] != "not stated"
        if statistics.pstdev(rescored(d, answerable, penalty) for d in draws) == 0:
            continue
        weighted = [row] * (2 if row["subfamily"] in DOUBLED else 1)
        (deep if any(d["supported"] and d["calls"] >= 3 for d in draws) else shallow).append(weighted)
    room = int(len(sum(deep, [])) * (1 - min_deep) / min_deep + 1e-9)
    random.Random(seed).shuffle(shallow)
    kept, used = [], 0
    for weighted in shallow:
        if used + len(weighted) <= room:
            kept.append(weighted)
            used += len(weighted)
    return sum(deep + kept, [])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--penalty", type=float, default=0.25)
    parser.add_argument("--min-deep", type=float, default=0.4)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.train.read_text().splitlines()]
    summary = json.loads(args.summary.read_text())
    picked = select(rows, summary, args.penalty, args.min_deep)
    random.Random(7).shuffle(picked)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in picked))
    draws = {entry["question"]: entry["draws"] for entry in summary}
    print(f"{'family':17} {'rows':>5} {'solve@8':>8} {'deep':>5} {'kept':>5} {'abstain':>8}")
    for family in sorted({entry["subfamily"] for entry in summary}):
        entries = [e for e in summary if e["subfamily"] == family]
        solve = statistics.mean(sum(d["supported"] for d in e["draws"]) / 8 for e in entries)
        deep = sum(any(d["supported"] and d["calls"] >= 3 for d in e["draws"]) for e in entries)
        abstain = statistics.mean(sum(d["abstained"] for d in e["draws"]) / 8 for e in entries)
        kept = sum(row["subfamily"] == family for row in picked)
        print(f"{family:17} {len(entries):5} {solve:8.3f} {deep:5} {kept:5} {abstain:8.3f}")
    deep_rows = sum(any(d["supported"] and d["calls"] >= 3 for d in draws[row["question"]]) for row in picked)
    baseline = statistics.mean(sum(d["abstained"] for d in draws[row["question"]]) / 8 for row in picked)
    calls = collections.Counter(d["calls"] for e in summary for d in e["draws"])
    print(f"kept {len(picked)} ({len({r['question'] for r in picked})} unique), deep share {deep_rows / len(picked):.2f}")
    print(f"s6a abstain rate on the kept set {baseline:.3f}; guard at 1.5x = {1.5 * baseline:.3f}; calls {dict(calls)}")


if __name__ == "__main__":
    main()
