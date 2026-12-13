#!/usr/bin/env python
"""Off-policy traces and training rows for the LUFFY-style mixed GRPO run (``modal_luffy8.py``).

A trace is one grounded, correct multi-hop or recovery episode on a hard training row, in the student's chat and tool
format: the stage-3 teacher's kept episodes (the environment's own verdict, stage 3's ``grounded`` rule) and the
synth6 lane's constructed episodes (built on the frozen web and accepted by the environment's grader). A teacher
episode needs three or more tool calls (a two-call episode is what the student already does) and wins over a
constructed one for the same question. Absent rows and correct abstentions are never traces. The
training rows are the hard training rows with a trace, byte for byte; their pages are the bundle's training pages.
"""

# ruff: noqa: T201

import argparse
import json
from collections import Counter
from pathlib import Path

TOOL_CALL_PRICE = 0.02
KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")
MIN_TEACHER_CALLS = 3
CONSTRUCTED_PATTERNS = {"multi_hop", "recovery"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def student_messages(messages: list[dict]) -> list[dict]:
    out = []
    for message in messages:
        kept = {key: message[key] for key in KEYS if message.get(key) is not None}
        if "tool_calls" in kept:
            kept["tool_calls"] = [
                {key: call[key] for key in ("id", "type", "function")} for call in kept["tool_calls"]
            ]
        out.append(kept)
    return out


def tool_calls(messages: list[dict]) -> int:
    return sum(len(m.get("tool_calls") or []) for m in messages if m["role"] == "assistant")


def grounded(episode: dict, row: dict) -> bool:
    info = episode.get("info") or {}
    grade = info.get("research") or {}
    return bool(
        not episode.get("generation_error")
        and episode["success"] is True
        and info.get("completed")
        and grade.get("correct")
        and grade.get("supported")
        and not grade["abstained"]
        and not grade["fabricated_citations"]
        and not grade["unread_citations"]
        and (row["subfamily"] == "multi_hop" or not grade["unsupported_citations"])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="hard bundle (train.jsonl, test.jsonl, fresh/)")
    parser.add_argument("--teacher", type=Path, required=True, help="stage-3 teacher-episodes.jsonl")
    parser.add_argument("--constructed", type=Path, help="synth6 constructed.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_lines = [line for line in (args.bundle / "train.jsonl").read_text().splitlines() if line.strip()]
    train = [json.loads(line) for line in train_lines]
    by_question = {row["question"]: i for i, row in enumerate(train)}
    evaluated = {
        row["question"] for split in ("test.jsonl", "fresh/test.jsonl") for row in read_jsonl(args.bundle / split)
    }
    system = None
    traces: dict[int, dict] = {}
    counts: Counter = Counter()

    def admit(index: int, messages: list[dict], reward: float, source: str, kind: str) -> None:
        nonlocal system
        row = train[index]
        if row["question"] in evaluated:
            raise ValueError(f"Trace question {row['question']!r} is an evaluation question")
        if [m["role"] for m in messages[:2]] != ["system", "user"] or messages[1]["content"] != row["question"]:
            raise ValueError(f"{source} trace for row {index} does not open with the system prompt and its question")
        if system is None:
            system = messages[0]["content"]
        if messages[0]["content"] != system:
            raise ValueError(f"{source} trace for row {index} has another system prompt")
        if messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls"):
            raise ValueError(f"{source} trace for row {index} does not end on a final reply")
        if index in traces:
            counts[(source, "duplicate")] += 1
            return
        traces[index] = {
            "prompt": row["question"],
            "messages": messages,
            "total_reward": reward,
            "info": {"source": source, "kind": kind, "row": index},
        }
        counts[(source, kind)] += 1

    _, *teacher = read_jsonl(args.teacher)
    for episode in sorted(teacher, key=lambda e: -e["reward"]):
        row = train[episode["index"]]
        if row["question"] != episode["id"]:
            raise ValueError(f"Teacher episode {episode['index']} does not match its training row")
        messages = student_messages(episode["messages"])
        if row["family"] == "absent" or not grounded(episode, row) or tool_calls(messages) < MIN_TEACHER_CALLS:
            counts[("teacher", "rejected")] += 1
            continue
        expected = round(1.0 - TOOL_CALL_PRICE * tool_calls(messages), 4)
        if round(episode["reward"], 4) != expected:
            raise ValueError(f"Teacher episode {episode['index']}: reward {episode['reward']} != {expected}")
        admit(episode["index"], messages, episode["reward"], "teacher", row["subfamily"])

    if args.constructed and args.constructed.is_file():
        meta = read_jsonl(args.constructed.with_name("constructed-meta.jsonl"))
        constructed = read_jsonl(args.constructed)
        if len(meta) != len(constructed):
            raise ValueError("constructed.jsonl and constructed-meta.jsonl differ in length")
        for info, example in zip(meta, constructed, strict=True):
            if info["pattern"] not in CONSTRUCTED_PATTERNS:
                counts[("constructed", "skipped_" + info["pattern"])] += 1
                continue
            messages = student_messages(example["messages"])
            if messages[1]["content"] != info["question"] or info["question"] not in by_question:
                raise ValueError(f"Constructed trace {info['question']!r} is not a hard training row")
            reward = round(1.0 - TOOL_CALL_PRICE * tool_calls(messages), 4)
            admit(by_question[info["question"]], messages, reward, "constructed", info["pattern"])

    args.output.mkdir(parents=True, exist_ok=True)
    order = sorted(traces)
    (args.output / "traces.jsonl").write_text("".join(json.dumps(traces[i]) + "\n" for i in order))
    (args.output / "train.jsonl").write_text("".join(train_lines[i] + "\n" for i in order))
    families = Counter(train[i]["subfamily"] for i in order)
    hops = Counter(tool_calls(traces[i]["messages"]) for i in order)
    summary = {"traces": len(order), "counts": {"/".join(k): v for k, v in sorted(counts.items())}}
    summary |= {"subfamilies": dict(families), "tool_calls": dict(sorted(hops.items()))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
