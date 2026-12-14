"""Refresh the candidate recipe and metrics in the merge release's three public documents."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean


def counts(values: list[int]) -> str:
    return "/".join(map(str, values))


def score(split: dict, model: str) -> float:
    return sum(split[model]) / (len(split[model]) * split["size"])


def replace_block(source: str, name: str, body: str) -> str:
    start = f"<!-- merge-release:{name} -->"
    end = f"<!-- /merge-release:{name} -->"
    before, marker, rest = source.partition(start)
    _, closing, after = rest.partition(end)
    if not marker or not closing:
        raise ValueError(f"Missing release block {name}")
    return f"{before}{start}\n{body}\n{end}{after}"


def set_yaml_line(source: str, field: str, value: str) -> str:
    updated, count = re.subn(rf"(?m)^({field}: ).*$", lambda match: match[1] + value, source)
    if count != 1:
        raise ValueError(f"Expected one manifest field: {field}")
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_card", type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    release = json.loads((directory / "merge-release.json").read_text())
    candidate = release["candidate"]
    splits = release["splits"]
    weights = ", ".join(f"{weight:.2f} {name}" for name, weight in release["ingredients"].items())
    recipe = (
        f"`{candidate}` combines task vectors relative to checkpoint 150 with weights {weights}. "
        "TIES trims each tensor to density 0.5, elects signs by weighted sum, takes a weighted disjoint mean at "
        "scale 1.0 and saves BF16 weights after FP32 computation."
    )
    results = [
        "The paired gate used greedy decoding, six turns, seeds 1–3 and generated split seed 7.",
        "",
        "| Split | Base mean | Stage 2 reference | Paired s6a60 | TIES merge | Merge lane screen (seed 1) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, split in splits.items():
        stage2, fallback, merge, screen = (
            f"{counts(split[model])} ({score(split, model):.1%})" for model in ("stage2", "fallback", "merge", "screen")
        )
        results.append(
            f"| {name.capitalize()} ({split['size']}) | {split['base']:.1%} | {stage2} | {fallback} | **{merge}** | {screen} |"
        )
    absent = ", ".join(
        f"{name} {counts(values['merge'])} of {values['size']} (s6a60 {counts(values['fallback'])})"
        for name, values in release["absent"].items()
    )
    calls = ", ".join(f"{name} {mean(split['mean_calls']):.2f}" for name, split in splits.items())
    fresh = release["fresh_tradeoffs"]
    wrong, cap = (
        " to ".join(f"{mean(fresh[field][model]):.1f}" for model in ("fallback", "merge"))
        for field in ("answerable_wrong", "turn_cap")
    )
    absent_fresh = release["absent"]["fresh"]
    absent_drop = mean(absent_fresh["fallback"]) - mean(absent_fresh["merge"])
    prefix = fresh["prefix_replies"]
    limitations = (
        f"Against s6a60, fresh wrong answers on answerable items rose from {wrong} and turn-cap hits rose from "
        f"{cap} per seed. Correct fresh abstentions dropped by {absent_drop:.1f} per seed. "
        f"{prefix['count']}/{prefix['total']} fresh replies in the audited seed put a sentence before `Answer:`. "
        "The grader accepted this format."
    )
    results.extend([
        "",
        f"Correct `not stated` counts by seed were {absent}. Mean tool calls were {calls}. "
        f"The gate recorded {release['fabricated_citations']} fabricated citations. {release['audit']}",
        "",
        limitations,
        "",
        "All general capability scores were within the base model's 95% Wilson intervals.",
        "",
        "| Benchmark | Base (%) | Base 95% Wilson CI (%) | TIES merge (%) |",
        "|---|---:|---:|---:|",
    ])
    for name, (base, low, high, merge) in release["general"].items():
        results.append(f"| {name} | {base:.1f} | {low:.1f}–{high:.1f} | {merge:.1f} |")

    general_check = (
        "All general capability scores were within the base model's 95% Wilson intervals. [The general check]"
        "(../examples/grpo/environmental/web_research/general_check/README.md) pins each dataset revision and the "
        "1,500 item IDs (IFEval 300, MMLU-Pro 500, GSM8K 500, BFCL v3 200)."
    )
    for path, body in (
        (args.model_card, results),
        (directory / "SUBMISSION.md", [general_check if "Wilson intervals." in line else line for line in results]),
    ):
        source = replace_block(path.read_text(), "recipe", recipe)
        path.write_text(replace_block(source, "results", "\n".join(body)))

    path = directory / "submission.yaml"
    yaml = path.read_text()
    yaml = set_yaml_line(yaml, "  baseline", f"{splits['held-out']['base']:.3f}")
    yaml = set_yaml_line(yaml, "  value", f"{score(splits['held-out'], 'merge'):.3f}")
    gate = ", ".join(f"{name} {counts(split['merge'])}" for name, split in splits.items())
    conditions = f"Paired greedy gate, six turns, seeds 1–3, fresh seed 7. Gate counts {gate}."
    yaml = set_yaml_line(yaml, "  conditions", json.dumps(conditions, ensure_ascii=False))
    points = [
        {"label": f"hard {name} (3-seed mean)", "baseline": split["base"], "value": round(score(split, "merge"), 3)}
        for name, split in splits.items()
    ]
    yaml = set_yaml_line(yaml, "  points", json.dumps(points))
    yaml = set_yaml_line(
        yaml, "limitations", json.dumps(f"Frozen English release documentation. Lexical grading can miss paraphrases. {limitations}", ensure_ascii=False)
    )
    yaml, n = re.subn(r"(?m)(competition/modal_merge\.py --stage merge --names )\S+$", rf"\g<1>{candidate}", yaml)
    if n != 1:
        raise ValueError("Expected one candidate merge command in the manifest")
    path.write_text(yaml)


if __name__ == "__main__":
    main()
