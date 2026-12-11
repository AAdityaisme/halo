#!/usr/bin/env python
"""Select one grounded web-research trajectory per hard training question."""

# ruff: noqa: T201
import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

SAMPLES = 8
MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")


def quality(episode: dict) -> tuple[float, int, int]:
    return episode["reward"], -episode["sample_index"], -episode["index"]


def select_rollouts(rows: list[dict], episodes: Iterable[dict], *, absent_items: int, train_items: int) -> list[dict]:
    best = {}
    for episode in episodes:
        index = episode["index"]
        info = episode.get("info") or {}
        grade = info.get("research") or {}
        absent = rows[index]["answer"] == "not stated"
        if (
            episode.get("generation_error")
            or episode["success"] is not True
            or not info.get("completed")
            or not grade.get("correct")
            or not grade.get("supported")
            or grade["abstained"] != absent
            or grade["fabricated_citations"]
            or grade["unread_citations"]
            or (not absent and grade["unsupported_citations"])
        ):
            continue
        if index not in best or quality(episode) > quality(best[index]):
            best[index] = episode
    answered = [episode for index, episode in best.items() if rows[index]["answer"] != "not stated"]
    abstentions = [episode for index, episode in best.items() if rows[index]["answer"] == "not stated"]
    cap = len(answered) * absent_items // (train_items - absent_items)
    kept = answered + sorted(abstentions, key=quality, reverse=True)[:cap]
    return sorted(kept, key=lambda episode: episode["index"])


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def checked_episodes(episodes: Iterable[dict], rows: list[dict]) -> Iterable[dict]:
    seen = set()
    for episode in episodes:
        index, sample = episode["index"], episode["sample_index"]
        key = index, sample
        if (
            not 0 <= index < len(rows)
            or not 0 <= sample < SAMPLES
            or key in seen
            or episode["id"] != rows[index]["question"]
        ):
            raise ValueError(f"Unexpected trajectory at row {index}, sample {sample}")
        if episode.get("generation_error") or "research" not in (episode.get("info") or {}):
            raise ValueError(f"Missing grader verdict at row {index}, sample {sample}")
        seen.add(key)
        yield episode
    if len(seen) != len(rows) * SAMPLES:
        raise ValueError(f"Expected {len(rows) * SAMPLES} trajectories, received {len(seen)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "sampled_rows", "trajectories", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    train = list(read_jsonl(args.train))
    rows = list(read_jsonl(args.sampled_rows))
    train_by_question = {row["question"]: row for row in train}
    if len(train_by_question) != len(train) or any(row != train_by_question.get(row["question"]) for row in rows):
        raise ValueError("Every sampled row must match a unique hard-training question")
    if len({row["question"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sampled training question")
    episodes = iter(read_jsonl(args.trajectories))
    meta = next(episodes)
    if (
        meta["type"] != "meta"
        or not meta["tools"]
        or meta["env_type"] != "web_research"
        or meta["num_samples"] != SAMPLES
        or meta["max_turns"] != 6
        or meta["rollout"]["temperature"] != 1.0
        or meta["seed"] != 7
        or Path(meta["dataset"]) != args.sampled_rows
    ):
        raise ValueError("Trajectories do not match the requested hard-training rollout settings")
    absent = sum(row["answer"] == "not stated" for row in train)
    picked = select_rollouts(rows, checked_episodes(episodes, rows), absent_items=absent, train_items=len(train))
    if not picked:
        raise ValueError("No correct, grounded training episodes")
    sources = [rows[episode["index"]] for episode in picked]
    write_jsonl(args.output / "train.jsonl", sources)
    write_jsonl(
        args.output / "selection.jsonl",
        ({key: episode[key] for key in ("index", "id", "sample_index", "reward")} for episode in picked),
    )
    write_jsonl(
        args.output / "sft.jsonl",
        (
            {
                "messages": [{key: msg[key] for key in MESSAGE_KEYS if key in msg} for msg in episode["messages"]],
                "tools": meta["tools"],
            }
            for episode in picked
        ),
    )
    families = Counter(row["subfamily"] for row in sources)
    summary = {
        "rows": len(sources),
        "abstentions": families["absent"],
        "abstain_share": families["absent"] / len(sources),
        "train_abstain_share": absent / len(train),
        "families": families,
    }
    (args.output / "selection-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
