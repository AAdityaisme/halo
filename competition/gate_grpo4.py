"""Stage-4 gate: a candidate's greedy judge-eval files against stage 2's paired RFT files (same measure() as stage 2).

usage: gate.py CANDIDATE_PREFIX [--seeds 1 2 3] [--splits heldout fresh gen-s7]
CANDIDATE_PREFIX is <dir>/<label>, files <prefix>-<split>-s<seed>.jsonl."""

# ruff: noqa: T201
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "work/halo-or-fc/runs/rft-2026-12-11"))
from gate import load, measure  # noqa: E402

BUNDLE = Path("/Users/aadi/.t3/worktrees/halo-or-fc/halo-submit-data/hf-dataset")
R2 = Path.home() / "work/halo-or-fc/runs/rft-2026-12-11"
RFT = R2 / "paired-judge/paired-judge/rft/rft"
SPLITS = {
    "heldout": BUNDLE / "test.jsonl",
    "fresh": BUNDLE / "fresh/test.jsonl",
    "gen-s7": R2 / "audit/gen-s7/test.jsonl",
}
FAM = ["multi_hop", "version_conflict", "distractor", "absent", "direct"]


def score(prefix, split, rows, seed):
    path = Path(f"{prefix}-{split}-s{seed}.jsonl")
    counts = measure(path, rows, seed)
    _, *episodes = load(path)
    fam = collections.Counter()
    calls = []
    for episode, row in zip(episodes, rows, strict=True):
        fam[row.get("subfamily", "?")] += bool(episode["info"]["research"]["supported"])
        calls.append(sum(len(m.get("tool_calls") or []) for m in episode["messages"] if m["role"] == "assistant"))
    return counts | {"family": dict(fam), "calls_mean": statistics.mean(calls), "calls_max": max(calls)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("--reference", default=str(RFT), help="the reference model's prefix (default: stage 2's RFT)")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    args = p.parse_args()
    out = {}
    for split in args.splits:
        rows = load(SPLITS[split])
        out[split] = {
            name: [score(prefix, split, rows, seed) for seed in args.seeds]
            for name, prefix in (("RFT", args.reference), ("candidate", args.candidate))
        }
    mean = lambda runs, key: statistics.mean(r[key] for r in runs)  # noqa: E731
    print(
        f"{'split':8} {'model':10} {'grounded per seed':22} {'mean %':>7} {'not-stated':>11} {'calls':>6}  family means"
    )
    for split, models in out.items():
        for name, runs in models.items():
            fam = {f: statistics.mean(r["family"].get(f, 0) for r in runs) for f in FAM}
            print(
                f"{split:8} {name:10} {str([r['grounded'] for r in runs]):22} {100 * mean(runs, 'grounded') / runs[0]['n']:7.2f}"
                f" {mean(runs, 'absent_correct'):5.1f}/{runs[0]['absent']:<5} {mean(runs, 'calls_mean'):6.2f}  "
                + " ".join(f"{f}={v:.1f}" for f, v in fam.items())
            )
    gate = {}
    def pp(s):
        return 100 * (mean(out[s]["candidate"], "grounded") - mean(out[s]["RFT"], "grounded")) / out[s]["RFT"][0]["n"]

    for s in out:
        gate[f"{s}_delta_pp"] = round(pp(s), 2)
        gate[f"{s}_not_stated_delta"] = mean(out[s]["candidate"], "absent_correct") - mean(
            out[s]["RFT"], "absent_correct"
        )
    if {"heldout", "fresh"} <= out.keys():
        n = out["heldout"]["RFT"][0]["n"] + out["fresh"]["RFT"][0]["n"]
        gain = sum(
            mean(out[s]["candidate"], "grounded") - mean(out[s]["RFT"], "grounded") for s in ("heldout", "fresh")
        )
        mh = statistics.mean(r["family"].get("multi_hop", 0) for r in out["heldout"]["candidate"]) - statistics.mean(
            r["family"].get("multi_hop", 0) for r in out["heldout"]["RFT"]
        )
        gate |= {
            "sum_delta_pp": round(100 * gain / n, 2),
            "heldout_multihop_delta_items": mh,
            "floors_ok": gate["heldout_delta_pp"] >= -0.5 and gate["fresh_delta_pp"] >= -0.5,
            "gain_ok": 100 * gain / n >= 3 or mh >= 8,
            "not_stated_ok": gate["heldout_not_stated_delta"] >= 0 and gate["fresh_not_stated_delta"] >= 0,
        }
        if "gen-s7" in out:
            gate["generated_ok"] = gate["gen-s7_delta_pp"] >= -1
    print(json.dumps(gate, indent=1))
    Path(f"{args.candidate}-gate.json").write_text(json.dumps({"counts": out, "gate": gate}, indent=1))


if __name__ == "__main__":
    main()
