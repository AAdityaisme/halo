#!/usr/bin/env python
"""Build the hard split of the web-research task from a release-note page pack, with no key and no network. Each item
of ``halo/data/web_qa_hard.py`` is labeled by the page the forced-read scaffold opens first (the top search hit for
the question verbatim, read at the default length), kept only when its gold span sits on one page of the frozen web
and a search for each release it needs finds that release's page, then sampled to the family caps and dropped on any
overlap with an earlier split or an old train set. Writes ``train.jsonl``/``train_pages.jsonl``,
``test.jsonl``/``pages.jsonl`` (held-out), ``fresh/test.jsonl``/``fresh/pages.jsonl`` and ``report.json``.

    python scripts/before_training/build_hard_web_qa.py --pack data/web-research/hard/pack.jsonl \\
        --spec examples/grpo/environmental/web_research/hard-series.json --output_dir data/web-research/hard \\
        --background train=data/web-research/train_pages.jsonl heldout=data/web-research/pages.jsonl \\
        fresh=data/web-research/fresh/pages.jsonl --avoid data/web-research/{train,test,fresh/test}.jsonl \\
        --avoid_pages data/web-research/train_pages.jsonl

A new seed withholds other releases and draws other templates and samples from the same pack, and a new pack (the
same series scraped later) asks about releases no earlier set saw: ``--splits fresh --seed 7 --output_dir <new dir>``.
"""

import argparse
import json
import os
import random
import re
from collections import Counter
from itertools import zip_longest
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import load_pages, save_jsonl, save_pages
from halo.data.web_qa_hard import SPLITS, HardSpec, build_hard_items, find_releases, load_hard_spec
from halo.environments.tasks.web_research import span_fold
from halo.environments.tools.web_pages import DEFAULT_PAGE_CHARS, render_page
from halo.environments.tools.web_search import DEFAULT_MAX_RESULTS
from halo.environments.tools.web_snapshot import WebSnapshot, url_key
from halo.log import configure_cli_logging

NGRAM = 8
_TOKEN = re.compile(r"\w+(?:[.-]\w+)*")
_RELEASE_TOKEN = re.compile(r"v?\d+(?:\.\d+)+")
_FILES = {
    "train": ("train.jsonl", "train_pages.jsonl"),
    "heldout": ("test.jsonl", "pages.jsonl"),
    "fresh": ("fresh/test.jsonl", "fresh/pages.jsonl"),
}

_snapshot: WebSnapshot | None = None


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the hard web-research split from a release-note page pack.")
    parser.add_argument("--pack", type=Path, required=True, help="pages.jsonl of the series' release pages.")
    parser.add_argument("--spec", type=Path, required=True, help="The series spec (hard-series.json).")
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Where the splits, their webs and report.json go."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Picks the withheld releases, templates and samples (default: %(default)s).",
    )
    parser.add_argument(
        "--splits", nargs="+", default=list(SPLITS), choices=SPLITS, help="Splits to build (default: all, in order)."
    )
    parser.add_argument(
        "--count",
        type=int,
        nargs=3,
        default=(1800, 300, 300),
        metavar=("TRAIN", "HELDOUT", "FRESH"),
        help="Items per split, at most (default: %(default)s).",
    )
    parser.add_argument(
        "--background",
        nargs="*",
        default=[],
        metavar="SPLIT=PAGES",
        help="A pages file whose pages join that split's web as unrelated background.",
    )
    parser.add_argument(
        "--withheld_share", type=float, default=0.2, help="Share of each split's release pages left off its web."
    )
    parser.add_argument(
        "--max_direct_share",
        type=float,
        nargs=3,
        default=(0.3, 0.2, 0.2),
        metavar=("TRAIN", "HELDOUT", "FRESH"),
        help="Most of each split that may be items whose verbatim first read already holds the gold span.",
    )
    parser.add_argument("--max_absent_share", type=float, default=0.25, help="Most of a split gold 'not stated'.")
    parser.add_argument(
        "--max_per_span",
        type=int,
        nargs=3,
        default=(5, 3, 3),
        metavar=("TRAIN", "HELDOUT", "FRESH"),
        help="Most items of each split sharing one gold span.",
    )
    parser.add_argument(
        "--max_first_url_share",
        type=float,
        default=0.15,
        help="Most of a split whose verbatim search opens one page first, so no single page makes the scaffold fail.",
    )
    parser.add_argument(
        "--avoid", type=Path, nargs="*", default=[], help="Earlier rows (an old train set) no question may overlap."
    )
    parser.add_argument(
        "--avoid_pages", type=Path, nargs="*", default=[], help="Pages (an old train web) no eval gold span may be on."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Processes searching the web (default: the CPU count).",
    )
    return parser.parse_args(argv)


def _ngrams(text: str) -> set[tuple[str, ...]]:
    """The folded question, and its token n-grams that hold a release (``3.9.16`` is one token) after the word naming
    it: two templates share their wording, and two products their version numbers, without sharing a release."""
    words = _TOKEN.findall(text.casefold())
    grams = (tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1))
    return {gram for gram in grams if any(_RELEASE_TOKEN.fullmatch(word) for word in gram[1:])} | {tuple(words)}


def _releases(item: dict[str, Any], spec: HardSpec) -> list[tuple[str, str]]:
    """The (product, version) pairs an item asks about: its release, and a bridge's target release."""
    pairs = [(spec.series[item["series"]].product, item["version"])]
    if "target_version" in item:
        bridge = next(
            b for b in spec.bridges if f"{b.fact}>{b.target_fact}" == item["kind"] and b.source == item["series"]
        )
        pairs.append((spec.series[bridge.target].product, item["target_version"]))
    return pairs


def _index_versions(questions: list[str], index: dict[str, list[str]]) -> None:
    """Adds each folded question to ``index`` under every version token it holds, ``v`` stripped."""
    for question in questions:
        folded = question.casefold()
        for word in _TOKEN.findall(folded):
            if _RELEASE_TOKEN.fullmatch(word):
                index.setdefault(word.removeprefix("v"), []).append(folded)


def _named_earlier(index: dict[str, list[str]], product: str, version: str) -> bool:
    """Whether an earlier question names this release: its version as a whole token and its product."""
    return any(product.casefold() in folded for folded in index.get(version, ()))


def _web(pack: list[WebPage], patterns: list[re.Pattern[str]], background: list[WebPage]) -> list[WebPage]:
    """The split's pack pages, then background pages of other URLs."""
    pages = [page for page in pack if any(pattern.search(page.url) for pattern in patterns)]
    held = {url_key(page.url) for page in pages}
    return pages + [page for page in background if url_key(page.url) not in held]


def _search_item(item: dict[str, Any]) -> tuple[str | None, str, list[list[str]]]:
    """The first hit for the question, that read's folded text, and the hits for each query that must find a hop."""
    hits = _snapshot.search(item["question"], DEFAULT_MAX_RESULTS)
    first = hits[0]["url"] if hits else None
    read = span_fold(render_page(_snapshot.page(first), DEFAULT_PAGE_CHARS)) if first else ""
    queries = item["hop_queries"][: len(item["hops"])]
    return (
        first,
        read,
        [[url_key(hit["url"]) for hit in _snapshot.search(query, DEFAULT_MAX_RESULTS)] for query in queries],
    )


def label_items(
    items: list[dict[str, Any]], web: list[WebPage], series_of: dict[str, str], workers: int
) -> tuple[list[dict[str, Any]], Counter]:
    """Each item with ``first_url``, ``first_read_has_evidence`` and ``subfamily``; drops an answerable item whose gold
    span more than one page holds, or one of whose releases a search for ``product version`` misses."""
    global _snapshot
    folded = [span_fold(page.markdown) for page in web]
    _snapshot = WebSnapshot(web)
    if workers == 1:
        searched = list(map(_search_item, items))
    else:
        with get_context("fork").Pool(workers) as pool:
            searched = pool.map(_search_item, items, chunksize=8)
    kept, dropped = [], Counter()
    for item, (first, read, hop_hits) in zip(items, searched, strict=True):
        span = span_fold(item["evidence"])
        if span and sum(span in text for text in folded) != 1:
            dropped["span_not_unique"] += 1
            continue
        if any(url_key(hop) not in hits for hop, hits in zip(item["hops"], hop_hits, strict=True)):
            dropped["release_not_findable"] += 1
            continue
        in_read = bool(span) and span in read
        subfamily = item["family"]
        if subfamily == "single_hop":
            sibling = first is not None and series_of.get(url_key(first)) == item["series"]
            subfamily = "direct" if in_read else "version_conflict" if sibling else "distractor"
        kept.append({**item, "first_url": first, "first_read_has_evidence": in_read, "subfamily": subfamily})
    return kept, dropped


def _select(groups: dict[str, list], size: int, direct_share: float, args: argparse.Namespace) -> list:
    """Up to ``size`` items: direct ones up to their share of ``size``, then the other subfamilies taken in turn,
    absent ones up to their share, and no first-opened page above ``max_first_url_share`` of ``size``."""
    per_first: Counter = Counter()
    caps = {"direct": int(direct_share * size), "absent": int(args.max_absent_share * size)}
    taken: Counter = Counter()
    others = [group for name, group in sorted(groups.items()) if name != "direct"]
    turns = [item for row in zip_longest(*others) for item in row if item is not None]
    chosen: list = []
    for item in groups.get("direct", []) + turns:
        if len(chosen) == size:
            break
        subfamily = item["subfamily"]
        if (
            taken[subfamily] < caps.get(subfamily, size)
            and per_first[item["first_url"]] < args.max_first_url_share * size
        ):
            taken[subfamily] += 1
            per_first[item["first_url"]] += 1
            chosen.append(item)
    return chosen


def sample_items(
    items: list[dict[str, Any]], count: int, direct_share: float, per_span_cap: int, args: argparse.Namespace
) -> list:
    """The largest selection of at most ``count`` items, at most ``per_span_cap`` per gold span, whose every share cap
    holds on its own size."""
    per_span: Counter = Counter()
    groups: dict[str, list] = {}
    for item in sorted(items, key=lambda item: random.Random(f"{args.seed}:{item['question']}").random()):
        key = (item["answer"], span_fold(item["evidence"])) if item["evidence"] else item["question"]
        if per_span[key] < per_span_cap:
            per_span[key] += 1
            groups.setdefault(item["subfamily"], []).append(item)
    chosen = next(
        (chosen for size in range(count, 0, -1) if len(chosen := _select(groups, size, direct_share, args)) == size),
        [],
    )
    random.Random(f"order:{args.seed}").shuffle(chosen)
    return chosen


def main(argv: list[str] | None = None) -> None:
    configure_cli_logging()
    args = parse_arguments(argv)
    spec = load_hard_spec(args.spec)
    pack = load_pages(args.pack)
    background = {split: load_pages(Path(path)) for split, path in (entry.split("=", 1) for entry in args.background)}
    releases = find_releases(pack, spec, DEFAULT_PAGE_CHARS)
    series_of = {url_key(release.page.url): release.series for release in releases}
    seen_questions = [json.loads(line)["question"] for path in args.avoid for line in path.open()]
    seen_grams = set().union(set(), *map(_ngrams, seen_questions))
    seen_versions: dict[str, list[str]] = {}
    _index_versions(seen_questions, seen_versions)
    seen_spans: set[str] = set()
    train_web = [span_fold(page.markdown) for path in args.avoid_pages for page in load_pages(path)]
    report: dict[str, Any] = {"seed": args.seed, "pack_pages": len(pack), "releases": len(releases), "splits": {}}
    for split, count, direct_share, per_span_cap in zip(
        SPLITS, args.count, args.max_direct_share, args.max_per_span, strict=True
    ):
        if split not in args.splits:
            continue
        patterns = [series.url for series in spec.series.values() if series.split == split]
        pages = _web(pack, patterns, background.get(split, []))
        items, web, skipped = build_hard_items(releases, pages, spec, split, args.seed, args.withheld_share)
        labeled, dropped = label_items(items, web, series_of, args.workers)
        dropped.update(skipped)
        clean = []
        for item in labeled:
            span = span_fold(item["evidence"])
            if _ngrams(item["question"]) & seen_grams:
                dropped["overlap_question_ngram"] += 1
            elif span and span in seen_spans:
                dropped["overlap_gold_span"] += 1
            elif any(_named_earlier(seen_versions, *release) for release in _releases(item, spec)):
                dropped["overlap_release_named_earlier"] += 1
            elif span and any(span in text for text in train_web):
                dropped["span_on_train_web"] += 1
            else:
                clean.append(item)
        chosen = sample_items(clean, count, direct_share, per_span_cap, args)
        seen_grams |= set().union(*(_ngrams(item["question"]) for item in chosen))
        _index_versions([item["question"] for item in chosen], seen_versions)
        seen_spans |= {span_fold(item["evidence"]) for item in chosen if item["evidence"]}
        if split == "train":
            train_web += [span_fold(page.markdown) for page in web]
        rows_file, pages_file = _FILES[split]
        (args.output_dir / rows_file).parent.mkdir(parents=True, exist_ok=True)
        save_jsonl(args.output_dir / rows_file, chosen)
        save_pages(args.output_dir / pages_file, web)
        report["splits"][split] = {
            "items": len(chosen),
            "web_pages": len(web),
            "candidates": len(items),
            "dropped": dict(dropped),
            "pool": dict(Counter(item["subfamily"] for item in clean)),
            "subfamily": dict(Counter(item["subfamily"] for item in chosen)),
            "kind": dict(Counter(item["kind"] for item in chosen)),
            "series": dict(Counter(item["series"] for item in chosen)),
            "first_read_misses_evidence": sum(not item["first_read_has_evidence"] for item in chosen),
            "top_first_urls": Counter(item["first_url"] for item in chosen).most_common(5),
        }
        print(split, json.dumps(report["splits"][split]))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
