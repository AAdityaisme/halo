#!/usr/bin/env python
"""Contamination check of the hard web-research split: each eval set against the training rows and the training web
of every ``--data`` dir, pooled (the hard split's and stage 1's). Exact and n-gram, through
``halo/data/web_qa_overlap.py`` (a gold span or question a training row repeats, a gold span a training page states)
and through the generator's own release checks (a release-bearing question 8-gram, or a
release a training question names). Hard questions come from shared templates, so a near-duplicate question that asks
about another release is listed as ``template_only`` and not counted. Prints one JSON summary per eval file, then each
counted overlap indented; ``--fail_on_overlap`` exits 1 on any.

    python scripts/before_training/check_hard_web_qa_overlap.py --data data/web-research/hard{,/stage1} \\
        --eval data/web-research/hard/test.jsonl data/web-research/hard/fresh/test.jsonl --fail_on_overlap
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from halo.data.web_qa import load_pages
from halo.data.web_qa_hard import HardSpec, load_hard_spec
from halo.data.web_qa_overlap import find_overlaps, find_short_spans
from halo.rewards.graders.matching import fold_span
from scripts.before_training.build_hard_web_qa import _index_versions, _named_earlier, _ngrams, _releases

SPEC = Path("examples/grpo/environmental/web_research/hard-series.json")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def check(train: list[dict], eval_items: list[dict], train_pages: list, spec: HardSpec) -> dict[str, Any]:
    """``{"summary": ..., "overlaps": [...]}`` for one eval set."""
    releases = [set(_releases(row, spec)) if "series" in row else set() for row in train]
    grams = Counter(gram for row in train for gram in _ngrams(row["question"]) if len(gram) == 8)
    named: dict[str, list[str]] = {}
    _index_versions([row["question"] for row in train], named)
    questions = {fold_span(row["question"]) for row in train}
    spans = {fold_span(row["evidence"]) for row in train if row.get("evidence")}
    found: list[dict[str, Any]] = []
    template_only = set()
    for overlap in find_overlaps(train, eval_items, train_pages):
        item = eval_items[overlap.eval_index]
        if overlap.kind == "question" and not set(_releases(item, spec)) & releases[int(overlap.train)]:
            template_only.add(overlap.eval_index)
            continue
        found.append({"check": f"ngram_{overlap.kind}", "eval_index": overlap.eval_index, "train": overlap.train})
    for index, item in enumerate(eval_items):
        if fold_span(item["question"]) in questions:
            found.append({"check": "exact_question", "eval_index": index})
        if item.get("evidence") and fold_span(item["evidence"]) in spans:
            found.append({"check": "exact_gold_span", "eval_index": index})
        if any(len(gram) == 8 and gram in grams for gram in _ngrams(item["question"])):
            found.append({"check": "release_question_8gram", "eval_index": index})
        for product, version in _releases(item, spec):
            if _named_earlier(named, product, version):
                found.append(
                    {"check": "release_named_in_train", "eval_index": index, "release": f"{product} {version}"}
                )
    short = find_short_spans(eval_items, train_pages)
    by_check = Counter(entry["check"] for entry in found)
    summary = {
        "eval_items": len(eval_items),
        "train_rows": len(train),
        "train_pages": len(train_pages),
        "contaminated_items": len({entry["eval_index"] for entry in found}),
        "by_check": {check: by_check.get(check, 0) for check in CHECKS},
        "template_only_items": len(template_only - {entry["eval_index"] for entry in found}),
        "short_span_on_train_page_items": len({overlap.eval_index for overlap in short}),
    }
    return {"summary": summary, "overlaps": found}


CHECKS = (
    "exact_question",
    "exact_gold_span",
    "ngram_span",
    "ngram_question",
    "ngram_page",
    "release_question_8gram",
    "release_named_in_train",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exact and n-gram overlap of the hard split's train and eval sets.")
    parser.add_argument(
        "--data", type=Path, nargs="+", required=True, help="Dirs holding train.jsonl and train_pages.jsonl, pooled."
    )
    parser.add_argument("--eval", type=Path, nargs="+", required=True, help="Eval item files (JSONL).")
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--fail_on_overlap", action="store_true")
    args = parser.parse_args(argv)
    spec = load_hard_spec(args.spec)
    train = [row for data in args.data for row in load_jsonl(data / "train.jsonl")]
    pages = [page for data in args.data for page in load_pages(data / "train_pages.jsonl")]
    contaminated = 0
    for path in args.eval:
        result = check(train, load_jsonl(path), pages, spec)
        contaminated += result["summary"]["contaminated_items"]
        print(json.dumps({"eval": str(path), **result["summary"]}))
        for entry in result["overlaps"]:
            print("  " + json.dumps(entry))
    return 1 if contaminated and args.fail_on_overlap else 0


if __name__ == "__main__":
    raise SystemExit(main())
