#!/usr/bin/env python
"""Fresh eval items with no API key: a seed and a page pack held out of training give the items (``test.jsonl``) and
the frozen web to answer them on (``pages.jsonl``), the same files for the same inputs.

    python scripts/before_training/generate_web_qa_items.py --pack data/web-research/generator/pages.jsonl \\
        --seed 7 --count 100 --exclude_pages data/web-research/train_pages.jsonl \\
        --exclude_items data/web-research/gen-s1/test.jsonl --output_dir data/web-research/gen-s7
"""

import argparse
import hashlib
import json
from pathlib import Path

from halo.data.web_qa import load_jsonl, load_pages, save_jsonl, save_pages
from halo.data.web_qa_cloze import build_cloze_items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seeded, credential-free web_research eval items from a page pack.")
    parser.add_argument("--pack", type=Path, required=True, help="Pages JSONL held out of training.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--absent_share", type=float, default=0.0, help="Share of pages withheld: gold 'not stated'.")
    parser.add_argument("--exclude_pages", type=Path, nargs="*", default=[], help="Pages no item may quote.")
    parser.add_argument("--exclude_items", type=Path, nargs="*", default=[], help="Item files not to repeat.")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    rows, web = build_cloze_items(
        load_pages(args.pack),
        seed=args.seed,
        count=args.count,
        exclude_pages=[page for path in args.exclude_pages for page in load_pages(path)],
        exclude_items=[row for path in args.exclude_items for row in load_jsonl(path)],
        absent_share=args.absent_share,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(args.output_dir / "test.jsonl", rows)
    save_pages(args.output_dir / "pages.jsonl", web)
    digests = {name: hashlib.sha256((args.output_dir / name).read_bytes()).hexdigest() for name in ("test.jsonl",)}
    print(json.dumps({"items": len(rows), "pages": len(web), "seed": args.seed, "sha256": digests}))
    return 0 if len(rows) == args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())
