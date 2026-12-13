#!/usr/bin/env python
"""One ReST round on s6a: its grounded-correct hard-train samples, deduplicated, balanced by call count, added to the
s6a training mix.

Each question keeps at most one trajectory per tool-call count. Answered rows with three or more calls are all kept;
two-call answered rows are drawn (seeded) until the three-plus rows are ``--long_share`` of answered rows, and
abstentions until they are the hard-train abstention share of the new rows. ``--max_rows`` caps the new rows,
removing two-call answered rows and abstentions first."""

# ruff: noqa: T201
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from build_rft import MESSAGE_KEYS, checked_episodes, read_jsonl, write_jsonl


def grounded(episode: dict, absent: bool) -> bool:
    info = episode.get("info") or {}
    grade = info.get("research") or {}
    return bool(
        not episode.get("generation_error")
        and episode["success"] is True
        and info.get("completed")
        and grade.get("correct")
        and grade.get("supported")
        and grade["abstained"] == absent
        and not grade["fabricated_citations"]
        and not grade["unread_citations"]
        and (absent or not grade["unsupported_citations"])
    )


def calls(messages: list[dict]) -> int:
    return sum(len(m.get("tool_calls") or ()) for m in messages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True, help="s6a's rft-train-s7.jsonl")
    parser.add_argument("--base_mix", type=Path, required=True, help="the s6a SFT mix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long_share", type=float, default=0.4)
    parser.add_argument("--max_rows", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rows = list(read_jsonl(args.train))
    episodes = iter(read_jsonl(args.trajectories))
    meta = next(episodes)
    if meta["type"] != "meta" or meta["num_samples"] != 8 or meta["max_turns"] != 6 or meta["rollout"]["temperature"] != 1.0:
        raise ValueError("Trajectories do not match the hard-training rollout settings")
    base = list(read_jsonl(args.base_mix))
    seen = {json.dumps(row["messages"], sort_keys=True) for row in base}
    by_mode: dict[tuple[int, int], dict] = {}
    stats = Counter()
    for episode in checked_episodes(episodes, rows):
        absent = rows[episode["index"]]["answer"] == "not stated"
        stats["sampled"] += 1
        if not grounded(episode, absent):
            continue
        stats["grounded"] += 1
        messages = [{key: m[key] for key in MESSAGE_KEYS if key in m} for m in episode["messages"]]
        key = json.dumps(messages, sort_keys=True)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        mode = (episode["index"], calls(messages))
        row = rows[episode["index"]]
        by_mode.setdefault(mode, {"messages": messages, "tools": meta["tools"], "absent": absent, "calls": mode[1], "question": row["question"]})
    rng = random.Random(args.seed)
    candidates = sorted(by_mode.items())
    long = [row for _, row in candidates if not row["absent"] and row["calls"] >= 3]
    short = [row for _, row in candidates if not row["absent"] and row["calls"] < 3]
    abstain = [row for _, row in candidates if row["absent"]]
    short = rng.sample(short, min(len(short), int(len(long) * (1 - args.long_share) / args.long_share)))
    train_absent = sum(row["answer"] == "not stated" for row in rows) / len(rows)
    answered = long + short
    abstain = rng.sample(abstain, min(len(abstain), int(len(answered) * train_absent / (1 - train_absent))))
    while len(long) + len(short) + len(abstain) > args.max_rows and (short or abstain):
        prefer_short = short and (not abstain or len(short) * train_absent >= len(abstain) * (1 - train_absent))
        (short if prefer_short else abstain).pop()
    added = long + short + abstain
    rng.shuffle(added)
    mix = [{"messages": row["messages"], "tools": row["tools"]} for row in base + added]
    text = "".join(json.dumps(row) + "\n" for row in mix)
    args.output.write_text(text)
    summary = {
        **stats,
        "distinct_modes": len(candidates),
        "added": len(added),
        "added_long_answered": len(long),
        "added_short_answered": len(short),
        "added_abstentions": len(abstain),
        "long_share_of_answered": round(len(long) / max(1, len(long) + len(short)), 3),
        "added_calls": dict(Counter(row["calls"] for row in added)),
        "rows": len(mix),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    write_jsonl(args.output.with_suffix(".summary.jsonl"), [summary])
    write_jsonl(args.output.with_suffix(".added.jsonl"), ({"messages": r["messages"], "question": r["question"]} for r in added))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
