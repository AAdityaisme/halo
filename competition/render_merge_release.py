"""Refresh the candidate recipe and metrics in the merge release's three public documents."""

import argparse
import json
import re
from pathlib import Path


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
        "Grounded accuracy from the greedy judge harness with six turns, seeds 1–3 and generated split seed 7.",
        "",
        "| Split | Base mean | Paired stage 2 | s6a | TIES merge |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, split in splits.items():
        stage2, s6a, merge = (f"{counts(split[model])} ({score(split, model):.1%})" for model in ("stage2", "s6a", "merge"))
        results.append(f"| {name.capitalize()} ({split['size']}) | {split['base']:.1%} | {stage2} | {s6a} | **{merge}** |")
    independent = ", ".join(f"{name} {counts(split['verified'])}" for name, split in splits.items())
    absent = ", ".join(
        f"{name} {counts(values['merge'])} of 66 versus {values['s6a']} of 66 for s6a"
        for name, values in release["absent"].items()
    )
    limitations = f"Correct abstentions on absent-gold questions were {absent}."
    results.extend([
        "",
        f"The independent greedy rerun measured {independent}. {release['audit']}",
        "",
        limitations,
        "",
        "General capability measurements used the same samples for the base and the merge.",
        "",
        "| Benchmark | Base (%) | Base 95% Wilson CI (%) | TIES merge (%) |",
        "|---|---:|---:|---:|",
    ])
    for name, (base, low, high, merge) in release["general"].items():
        results.append(f"| {name} | {base:.1f} | {low:.1f}–{high:.1f} | {merge:.1f} |")

    for path in (args.model_card, directory / "SUBMISSION.md"):
        source = replace_block(path.read_text(), "recipe", recipe)
        path.write_text(replace_block(source, "results", "\n".join(results)))

    path = directory / "submission.yaml"
    yaml = path.read_text()
    yaml = set_yaml_line(yaml, "  minutes", f"{release['judge_seconds'] / 60:.2f}")
    yaml = set_yaml_line(yaml, "  baseline", f"{splits['held-out']['base']:.3f}")
    yaml = set_yaml_line(yaml, "  value", f"{score(splits['held-out'], 'merge'):.3f}")
    gate = ", ".join(f"{name} {counts(split['merge'])}" for name, split in splits.items())
    conditions = f"Greedy judge, six turns, seeds 1–3, fresh seed 7. Gate counts {gate}. Independent rerun {independent}."
    yaml = set_yaml_line(yaml, "  conditions", json.dumps(conditions, ensure_ascii=False))
    points = [
        {"label": f"hard {name} (3-seed mean)", "baseline": split["base"], "value": round(score(split, "merge"), 3)}
        for name, split in splits.items()
    ]
    yaml = set_yaml_line(yaml, "  points", json.dumps(points))
    yaml = set_yaml_line(
        yaml, "limitations", json.dumps(f"Frozen English release documentation. Lexical grading can miss paraphrases. {limitations}")
    )
    yaml, n = re.subn(r"(?m)(competition/modal_merge\.py --stage merge --names )\S+$", rf"\g<1>{candidate}", yaml)
    if n != 1:
        raise ValueError("Expected one candidate merge command in the manifest")
    path.write_text(yaml)


if __name__ == "__main__":
    main()
