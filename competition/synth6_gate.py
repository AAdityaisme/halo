"""Score a synth6 candidate against stage 2 from judge-eval trajectories: grounded correct per seed, per family,
"not stated" accuracy and mean tool calls, plus the lane's adoption gate on a paired run.

usage: synth6_gate.py BUNDLE GENERATED_TEST STAGE2_DIR CANDIDATE_DIR [--seeds 1 2 3]
Each DIR holds ``<label>-<split>-s<seed>.jsonl`` with label ``rft`` (stage 2) or ``cand``."""

# ruff: noqa: T201
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def measure(path: Path, rows: list[dict], seed: int) -> dict:
    meta, *episodes = load(path)
    assert meta["type"] == "meta" and meta["env_type"] == "web_research"
    assert (meta["seed"], meta["max_turns"], meta["num_samples"]) == (seed, 6, 1)
    assert meta["rollout"]["temperature"] == 0 and len(episodes) == len(rows)
    out = Counter(n=len(rows))
    calls = []
    for i, (episode, row) in enumerate(zip(episodes, rows, strict=True)):
        assert episode["index"] == i and not episode.get("generation_error")
        assert next(m["content"] for m in episode["messages"] if m["role"] == "user") == row["question"]
        verdict = episode["info"]["research"]
        family = row["family"]
        out["grounded"] += verdict["supported"]
        out[f"n/{family}"] += 1
        out[f"grounded/{family}"] += verdict["supported"]
        if row["answer"] == "not stated":
            out["absent_correct"] += verdict["correct"] and verdict["abstained"]
        calls.append(episode["info"]["total_tool_calls"])
        out["retried_search"] += sum(
            1 for m in episode["messages"] for c in m.get("tool_calls") or [] if c["function"]["name"] == "web_search"
        ) > 1
    out["tool_calls_x1000"] = round(1000 * mean(calls))
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("stage2", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    splits = {"heldout": args.bundle / "test.jsonl", "fresh": args.bundle / "fresh/test.jsonl", "gen-s7": args.generated}
    results = {}
    for split, items in splits.items():
        rows = load(items)
        for label, directory in (("rft", args.stage2), ("cand", args.candidate)):
            files = [directory / f"{label}-{split}-s{seed}.jsonl" for seed in args.seeds]
            if all(f.is_file() for f in files):
                results.setdefault(split, {})[label] = [measure(f, rows, s) for f, s in zip(files, args.seeds, strict=True)]
    gate = {}
    for split, by in results.items():
        if "cand" not in by or "rft" not in by:
            continue
        old, new = (by[k] for k in ("rft", "cand"))
        pp = lambda g, key="grounded": 100 * mean(r[key] / r["n"] for r in g)  # noqa: E731
        gate[split] = {
            "rft_pp": pp(old),
            "cand_pp": pp(new),
            "delta_pp": pp(new) - pp(old),
            "rft_multi_hop_items": [r.get("grounded/multi_hop", 0) for r in old],
            "cand_multi_hop_items": [r.get("grounded/multi_hop", 0) for r in new],
            "absent_delta_items": mean(r["absent_correct"] for r in new) - mean(r["absent_correct"] for r in old),
            "rft_tool_calls": mean(r["tool_calls_x1000"] for r in old) / 1000,
            "cand_tool_calls": mean(r["tool_calls_x1000"] for r in new) / 1000,
        }
    if {"heldout", "fresh", "gen-s7"} <= gate.keys():
        h, f, g = gate["heldout"], gate["fresh"], gate["gen-s7"]
        mh = mean(h["cand_multi_hop_items"]) - mean(h["rft_multi_hop_items"])
        gate["adopt"] = {
            "heldout_within_0.5pp": h["delta_pp"] >= -0.5,
            "fresh_within_0.5pp": f["delta_pp"] >= -0.5,
            "sum_plus_3pp_or_multihop_plus_8": h["delta_pp"] + f["delta_pp"] >= 3 or mh >= 8,
            "heldout_multi_hop_delta_items": mh,
            "generated_not_lower_1pp": g["delta_pp"] >= -1,
            "not_stated_not_lower": h["absent_delta_items"] >= 0 and f["absent_delta_items"] >= 0,
        }
    print(json.dumps({"counts": results, "gate": gate}, indent=1))


if __name__ == "__main__":
    main()
