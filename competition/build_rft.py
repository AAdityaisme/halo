#!/usr/bin/env python
"""Select one grounded web-research trajectory per hard training question."""

# ruff: noqa: T201
import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

SAMPLES = 8
MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")


def _canonical_args(raw_args: object) -> str:
    if isinstance(raw_args, str):
        try:
            return json.dumps(json.loads(raw_args), sort_keys=True, ensure_ascii=False)
        except ValueError:
            return raw_args
    return json.dumps(raw_args, sort_keys=True, ensure_ascii=False)


def _tool_calls_of(messages: Iterable[dict]) -> list[tuple[str, str]]:
    calls = []
    for msg in messages:
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or ():
                fn = call.get("function") or {}
                calls.append((str(fn.get("name", "")), _canonical_args(fn.get("arguments", ""))))
    return calls


def distinct_tool_calls(episode: dict) -> int:
    """Count distinct (tool_name, canonical_arguments) calls across assistant turns."""
    return len(set(_tool_calls_of(episode.get("messages") or ())))


def quality(episode: dict) -> tuple[float, int, int]:
    return episode["reward"], -episode["sample_index"], -episode["index"]


def diverse_quality(episode: dict) -> tuple[int, float, int, int]:
    return distinct_tool_calls(episode), episode["reward"], -episode["sample_index"], -episode["index"]


def select_rollouts(
    rows: list[dict],
    episodes: Iterable[dict],
    *,
    absent_items: int,
    train_items: int,
    prefer_diverse_tools: bool = False,
) -> list[dict]:
    rank = diverse_quality if prefer_diverse_tools else quality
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
        if index not in best or rank(episode) > rank(best[index]):
            best[index] = episode
    answered = [episode for index, episode in best.items() if rows[index]["answer"] != "not stated"]
    abstentions = [episode for index, episode in best.items() if rows[index]["answer"] == "not stated"]
    cap = len(answered) * absent_items // (train_items - absent_items)
    kept = answered + sorted(abstentions, key=rank, reverse=True)[:cap]
    return sorted(kept, key=lambda episode: episode["index"])


def canonical_trajectory_key(sft_row: dict) -> str:
    """Serialize prompt and trajectory messages independently of random tool_call IDs."""
    normalized = []
    for msg in sft_row.get("messages") or ():
        entry: dict[str, object] = {"role": msg.get("role"), "content": msg.get("content")}
        if "name" in msg:
            entry["name"] = msg["name"]
        if msg.get("tool_calls"):
            entry["tool_calls"] = [
                {
                    "name": (call.get("function") or {}).get("name", ""),
                    "arguments": _canonical_args((call.get("function") or {}).get("arguments", "")),
                }
                for call in msg["tool_calls"]
            ]
        normalized.append(entry)
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False)


def tool_call_stats(sft_rows: Iterable[dict]) -> dict:
    """Summarize total/distinct tool calls and re-search-after-read trajectories."""
    total_hist: Counter[str] = Counter()
    distinct_hist: Counter[str] = Counter()
    re_search = 0
    rows_count = 0
    total_sum = 0
    for row in sft_rows:
        rows_count += 1
        calls = _tool_calls_of(row.get("messages") or ())
        total_hist[str(len(calls))] += 1
        distinct_hist[str(len(set(calls)))] += 1
        total_sum += len(calls)
        saw_read = False
        for name, _ in calls:
            if name == "read_page":
                saw_read = True
            elif name == "web_search" and saw_read:
                re_search += 1
                break
    return {
        "mean_tool_calls": total_sum / rows_count if rows_count else 0.0,
        "three_plus_tool_calls": sum(v for k, v in total_hist.items() if int(k) >= 3),
        "re_search_after_read": re_search,
        "tool_call_counts": dict(sorted(total_hist.items(), key=lambda kv: int(kv[0]))),
        "distinct_tool_call_counts": dict(sorted(distinct_hist.items(), key=lambda kv: int(kv[0]))),
    }


def _cap_abstention_pairs(
    pairs: list[tuple[dict, dict]], *, absent_items: int | None, train_items: int | None
) -> list[tuple[dict, dict]]:
    if absent_items is None or train_items is None:
        return pairs
    answered = [(t, s) for t, s in pairs if t["answer"] != "not stated"]
    abstentions = [(t, s) for t, s in pairs if t["answer"] == "not stated"]
    cap = len(answered) * absent_items // (train_items - absent_items)
    if len(abstentions) <= cap:
        return pairs
    kept_abs = sorted(
        abstentions,
        key=lambda pair: len(set(_tool_calls_of(pair[1].get("messages") or ()))),
        reverse=True,
    )[:cap]
    return answered + kept_abs


def union_sft_sets(
    base_dir: Path,
    extra_dir: Path,
    output_dir: Path,
    *,
    absent_items: int | None = None,
    train_items: int | None = None,
) -> dict:
    """Union two (train.jsonl, sft.jsonl) directories, deduplicating by prompt and canonical trajectory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kept_pairs: list[tuple[dict, dict]] = []
    seen: set[str] = set()
    duplicates = 0
    base_rows = 0
    extra_rows = 0
    for idx, src_dir in enumerate((base_dir, extra_dir)):
        train_rows = list(read_jsonl(src_dir / "train.jsonl"))
        sft_rows = list(read_jsonl(src_dir / "sft.jsonl"))
        if len(train_rows) != len(sft_rows):
            raise ValueError(f"Mismatched train/sft lengths in {src_dir}: {len(train_rows)} vs {len(sft_rows)}")
        if idx == 0:
            base_rows = len(sft_rows)
        else:
            extra_rows = len(sft_rows)
        for trn, sft in zip(train_rows, sft_rows, strict=True):
            key = canonical_trajectory_key(sft)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            kept_pairs.append((trn, sft))
    kept_pairs = _cap_abstention_pairs(kept_pairs, absent_items=absent_items, train_items=train_items)
    kept_train = [t for t, _ in kept_pairs]
    kept_sft = [s for _, s in kept_pairs]
    write_jsonl(output_dir / "train.jsonl", kept_train)
    write_jsonl(output_dir / "sft.jsonl", kept_sft)
    families = Counter(row["subfamily"] for row in kept_train)
    summary = {
        "rows": len(kept_sft),
        "base_rows": base_rows,
        "extra_rows": extra_rows,
        "duplicates_dropped": duplicates,
        "abstentions": families["absent"],
        "abstain_share": families["absent"] / len(kept_sft) if kept_sft else 0.0,
        "families": dict(families),
        "tools": tool_call_stats(kept_sft),
    }
    (output_dir / "union-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_balanced_mix(
    rest_dir: Path,
    constructed_path: Path,
    hard_train_path: Path,
    output_dir: Path,
    *,
    absent_items: int,
    train_items: int,
    max_non_direct_two_call: int = 34,
    seed: int = 7,
) -> dict:
    """Combine constructed multi-call trajectories with clean 2-call ReST rows and stage-2 abstention cap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hard_by_q = {row["question"]: row for row in read_jsonl(hard_train_path)}
    constructed_ans: list[tuple[dict, dict]] = []
    constructed_abs: list[tuple[dict, dict]] = []
    seen: set[str] = set()
    for sft in read_jsonl(constructed_path):
        question = sft["messages"][1]["content"]
        trn = hard_by_q[question]
        key = canonical_trajectory_key(sft)
        if key in seen:
            continue
        seen.add(key)
        if trn["answer"] == "not stated":
            constructed_abs.append((trn, sft))
        else:
            constructed_ans.append((trn, sft))

    rest_train = list(read_jsonl(rest_dir / "train.jsonl"))
    rest_sft = list(read_jsonl(rest_dir / "sft.jsonl"))
    direct_two: list[tuple[dict, dict]] = []
    other_two: list[tuple[dict, dict]] = []
    rest_abs_two: list[tuple[dict, dict]] = []
    for trn, sft in zip(rest_train, rest_sft, strict=True):
        key = canonical_trajectory_key(sft)
        if key in seen:
            continue
        n_calls = len(_tool_calls_of(sft.get("messages") or ()))
        if n_calls != 2:
            continue
        seen.add(key)
        if trn["answer"] == "not stated":
            rest_abs_two.append((trn, sft))
        elif trn["subfamily"] == "direct":
            direct_two.append((trn, sft))
        else:
            other_two.append((trn, sft))

    rng = random.Random(seed)
    rng.shuffle(other_two)
    rng.shuffle(rest_abs_two)
    answerable = direct_two + other_two[:max_non_direct_two_call] + constructed_ans
    cap = len(answerable) * absent_items // (train_items - absent_items)
    needed_rest_abs = max(0, cap - len(constructed_abs))
    abstentions = constructed_abs + rest_abs_two[:needed_rest_abs]
    if len(abstentions) > cap:
        abstentions = abstentions[:cap]
    combined = answerable + abstentions
    kept_train = [t for t, _ in combined]
    kept_sft = [s for _, s in combined]
    write_jsonl(output_dir / "train.jsonl", kept_train)
    write_jsonl(output_dir / "sft.jsonl", kept_sft)
    families = Counter(row["subfamily"] for row in kept_train)
    stats = tool_call_stats(kept_sft)
    ans_three_plus = sum(
        1 for t, s in zip(kept_train, kept_sft, strict=True) if t["answer"] != "not stated" and len(_tool_calls_of(s["messages"])) >= 3
    )
    summary = {
        "rows": len(kept_sft),
        "answerable_rows": len(answerable),
        "answerable_three_plus": ans_three_plus,
        "answerable_three_plus_share": ans_three_plus / len(answerable) if answerable else 0.0,
        "direct_two_call_rows": len(direct_two),
        "abstentions": families["absent"],
        "abstain_share": families["absent"] / len(kept_sft) if kept_sft else 0.0,
        "families": dict(families),
        "tools": stats,
    }
    (output_dir / "mix-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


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
    parser.add_argument("--prefer-diverse-tools", action="store_true")
    parser.add_argument("--union", type=Path, default=None, help="Existing (train.jsonl, sft.jsonl) dir to union with.")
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
    picked = select_rollouts(
        rows,
        checked_episodes(episodes, rows),
        absent_items=absent,
        train_items=len(train),
        prefer_diverse_tools=args.prefer_diverse_tools,
    )
    if not picked:
        raise ValueError("No correct, grounded training episodes")
    selection_dir = args.output / "round2" if args.union is not None else args.output
    selection_dir.mkdir(parents=True, exist_ok=True)
    sources = [rows[episode["index"]] for episode in picked]
    sft_rows = [
        {
            "messages": [{key: msg[key] for key in MESSAGE_KEYS if key in msg} for msg in episode["messages"]],
            "tools": meta["tools"],
        }
        for episode in picked
    ]
    write_jsonl(selection_dir / "train.jsonl", sources)
    write_jsonl(
        selection_dir / "selection.jsonl",
        ({key: episode[key] for key in ("index", "id", "sample_index", "reward")} for episode in picked),
    )
    write_jsonl(selection_dir / "sft.jsonl", sft_rows)
    families = Counter(row["subfamily"] for row in sources)
    summary = {
        "rows": len(sources),
        "abstentions": families["absent"],
        "abstain_share": families["absent"] / len(sources),
        "train_abstain_share": absent / len(train),
        "families": dict(families),
        "tools": tool_call_stats(sft_rows),
    }
    (selection_dir / "selection-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    if args.union is not None:
        union_summary = union_sft_sets(
            args.union, selection_dir, args.output, absent_items=absent, train_items=len(train)
        )
        print(json.dumps({"union": union_summary}))


if __name__ == "__main__":
    main()
