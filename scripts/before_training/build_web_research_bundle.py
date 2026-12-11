#!/usr/bin/env python
"""The web-research data as one bundle to pin on the Hub: the training pages of a hash-chosen slice of hosts become the
item generator's page pack (their rows leave training); every training row and page that shares a gold span or a
question with a held-out or fresh item leaves training too; the generator's seed-1 split is written beside them. Writes
``contamination.json`` (overlap before and after) and ``SHA256SUMS``. Same inputs, same bundle.

    python scripts/before_training/build_web_research_bundle.py data/web-research ../hf-dataset
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from halo.data.web_qa import load_jsonl, load_pages, save_jsonl, save_pages
from halo.data.web_qa_cloze import build_cloze_items
from halo.data.web_qa_overlap import find_overlaps, find_short_spans, summarize_overlaps

_COPIED = ("test.jsonl", "pages.jsonl", "fresh/test.jsonl", "fresh/pages.jsonl")


def _host(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def _pack_hosts(pages: list, percent: int, max_pages: int) -> set[str]:
    """Hosts in a hash-chosen ``percent`` of all, leaving out a host with more than ``max_pages`` pages."""
    counts = Counter(_host(page.url) for page in pages)
    return {
        host
        for host, count in counts.items()
        if count <= max_pages and int(hashlib.sha256(host.encode()).hexdigest(), 16) % 100 < percent
    }


def _overlap_report(train: list[dict], pages: list, evals: dict[str, list[dict]]) -> dict[str, dict]:
    return {name: summarize_overlaps(find_overlaps(train, items, pages)) for name, items in evals.items()}


def _short_span_report(pages: list, evals: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Per eval split, each item whose short gold span training pages state, with how many pages."""
    report = {}
    for name, items in evals.items():
        pages_by_item = Counter(overlap.eval_index for overlap in find_short_spans(items, pages))
        report[name] = [
            {"question": items[index]["question"], "evidence": items[index]["evidence"], "train_pages": count}
            for index, count in sorted(pages_by_item.items())
        ]
    return report


def _dropped_counts(
    train: list[dict], train_pages: list, pack_urls: set[str], span_urls: set[str], overlapping: set[int]
) -> dict[str, int]:
    """Disjoint reasons, first match wins: a row's page went to the pack, its page states an eval span, or the row
    itself overlaps an eval item."""
    reasons = Counter(
        "rows_on_pack_pages"
        if row["source_url"] in pack_urls
        else "rows_on_pages_stating_eval_spans"
        if row["source_url"] in span_urls
        else "rows_overlapping_eval_items"
        for index, row in enumerate(train)
        if row["source_url"] in pack_urls | span_urls or index in overlapping
    )
    return {
        "rows_on_pack_pages": reasons["rows_on_pack_pages"],
        "rows_on_pages_stating_eval_spans": reasons["rows_on_pages_stating_eval_spans"],
        "rows_overlapping_eval_items": reasons["rows_overlapping_eval_items"],
        "pages_to_pack": sum(page.url in pack_urls for page in train_pages),
        "pages_stating_eval_spans": sum(page.url in span_urls for page in train_pages),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decontaminated, hash-listed web-research bundle with a page pack.")
    parser.add_argument("source", type=Path, help="A build_web_qa_dataset.py output dir with a fresh/ subdir.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pack_percent", type=int, default=12, help="Share of training hosts held out, in percent.")
    parser.add_argument("--pack_host_pages", type=int, default=10, help="A host with more pages stays in training.")
    parser.add_argument("--gen_seed", type=int, default=1)
    parser.add_argument("--gen_items", type=int, default=60)
    args = parser.parse_args(argv)

    train, train_pages = load_jsonl(args.source / "train.jsonl"), load_pages(args.source / "train_pages.jsonl")
    evals = {"heldout": load_jsonl(args.source / "test.jsonl"), "fresh": load_jsonl(args.source / "fresh/test.jsonl")}
    before = _overlap_report(train, train_pages, evals)

    hosts = _pack_hosts(train_pages, args.pack_percent, args.pack_host_pages)
    pack = [page for page in train_pages if _host(page.url) in hosts]
    pack_urls = {page.url for page in pack}
    found = [o for items in evals.values() for o in find_overlaps(train, items, train_pages)]
    span_urls = {overlap.train for overlap in found if overlap.kind == "page"} - pack_urls
    dropped_urls = pack_urls | span_urls
    dropped_rows = {int(overlap.train) for overlap in found if overlap.kind != "page"}
    kept_pages = [page for page in train_pages if page.url not in dropped_urls]
    kept = [row for i, row in enumerate(train) if i not in dropped_rows and row["source_url"] not in dropped_urls]
    after = _overlap_report(kept, kept_pages, evals)

    generated, generated_web = build_cloze_items(
        pack, seed=args.gen_seed, count=args.gen_items, exclude_pages=kept_pages
    )
    after[f"gen-s{args.gen_seed}"] = summarize_overlaps(find_overlaps(kept, generated, kept_pages))

    out = args.output
    for name in _COPIED:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.source / name, out / name)
    save_jsonl(out / "train.jsonl", kept)
    save_pages(out / "train_pages.jsonl", kept_pages)
    (out / "generator").mkdir(exist_ok=True)
    save_pages(out / "generator/pages.jsonl", pack)
    (out / f"gen-s{args.gen_seed}").mkdir(exist_ok=True)
    save_jsonl(out / f"gen-s{args.gen_seed}/test.jsonl", generated)
    save_pages(out / f"gen-s{args.gen_seed}/pages.jsonl", generated_web)
    report = {
        "train_rows": {"before": len(train), "after": len(kept)},
        "train_pages": {"before": len(train_pages), "after": len(kept_pages)},
        "generator_pack": {"pages": len(pack), "hosts": len({_host(page.url) for page in pack})},
        "dropped": _dropped_counts(train, train_pages, pack_urls, span_urls, dropped_rows),
        "generated": {"seed": args.gen_seed, "items": len(generated), "pages": len(generated_web)},
        "overlap_before": before,
        "overlap_after": after,
        "short_spans_on_train_pages_after": _short_span_report(
            kept_pages, {**evals, f"gen-s{args.gen_seed}": generated}
        ),
    }
    (out / "contamination.json").write_text(json.dumps(report, indent=2) + "\n")
    files = sorted(path for path in out.rglob("*.jsonl") if path.is_file()) + [out / "contamination.json"]
    sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}" for path in files]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not any(summary["items"] for summary in after.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
