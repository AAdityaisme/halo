#!/usr/bin/env python
"""Contamination check: every eval item whose gold span or question a training row repeats, exactly or as a near
duplicate, or whose gold span a training page states. Prints one JSON summary per eval file and every overlap, and,
apart, the training pages that state a gold span too short to name a fact; exits 1 on any overlap with
``--fail_on_overlap``.

    python scripts/before_training/check_web_qa_overlap.py --train data/web-research/train.jsonl \\
        --train_pages data/web-research/train_pages.jsonl \\
        --eval data/web-research/test.jsonl data/web-research/fresh/test.jsonl --fail_on_overlap
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from halo.data.web_qa import load_jsonl, load_pages
from halo.data.web_qa_overlap import find_overlaps, find_short_spans, summarize_overlaps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exact and near-duplicate overlap between training data and evals.")
    parser.add_argument("--train", type=Path, required=True, help="Training rows (JSONL).")
    parser.add_argument("--train_pages", type=Path, help="The training frozen web (pages JSONL).")
    parser.add_argument("--eval", type=Path, nargs="+", required=True, help="Eval item files (JSONL).")
    parser.add_argument("--fail_on_overlap", action="store_true")
    args = parser.parse_args(argv)
    train = load_jsonl(args.train)
    pages = load_pages(args.train_pages) if args.train_pages else []
    found = 0
    for path in args.eval:
        items = load_jsonl(path)
        overlaps = find_overlaps(train, items, pages)
        found += len(overlaps)
        summary = {"eval": str(path), "eval_items": len(items), "train_rows": len(train), "train_pages": len(pages)}
        short = find_short_spans(items, pages)
        print(
            json.dumps({**summary, "overlap": summarize_overlaps(overlaps), "short_spans": summarize_overlaps(short)})
        )
        for overlap in overlaps + short:
            print("  " + json.dumps({**asdict(overlap), "question": items[overlap.eval_index]["question"]}))
    return 1 if found and args.fail_on_overlap else 0


if __name__ == "__main__":
    raise SystemExit(main())
