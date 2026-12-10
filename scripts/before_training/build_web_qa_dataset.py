#!/usr/bin/env python
"""Build a grounded QA dataset from the web: Firecrawl searches, scrapes or crawls pages to markdown, an
OpenAI-compatible model (OpenRouter by default) writes question-answer pairs from each passage, and only pairs whose
quoted evidence is in the passage are kept. Writes ``pages.jsonl``, ``train_pages.jsonl`` (every page no test row came
from: the frozen web to train on) and ``train.jsonl``/``test.jsonl``, whose rows
train SFT (``messages``), online GRPO and the ``qa_search`` environment (``prompt``, ``answer``).

    FIRECRAWL_API_KEY=fc-... OPENROUTER_API_KEY=sk-or-... python scripts/before_training/build_web_qa_dataset.py \\
        --search "Halo LLM post-training toolkit" --crawl https://docs.example.com --crawl_limit 20 \\
        --model qwen/qwen4-35b-a3b --output_dir data/web-qa
"""

import argparse
import asyncio
import json
import random
import re
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

from halo.data.sources.firecrawl import FirecrawlClient
from halo.data.web_qa import (
    Passage,
    build_web_qa_rows,
    collect_pages,
    load_pages,
    save_jsonl,
    save_pages,
    split_passages,
)
from halo.env import env_str
from halo.environments.tools.web_snapshot import url_key
from halo.inference.endpoints import DEFAULT_OPENROUTER_BASE_URL, HOSTED_API_KEY_VARIABLES
from halo.inference.openai_client import build_openai_client
from halo.log import configure_cli_logging


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a grounded QA dataset from web pages (Firecrawl + an LLM).")
    source = parser.add_argument_group("pages (Firecrawl)")
    source.add_argument("--search", action="append", default=[], help="A web search query; repeatable.")
    source.add_argument(
        "--queries_file", type=Path, default=None, help="More queries, one a line; blank and '#' lines are skipped."
    )
    source.add_argument("--tbs", default=None, help="Search time filter, e.g. qdr:m for pages of the past month.")
    source.add_argument(
        "--max_firecrawl_credits",
        type=int,
        default=500,
        help="Stop sending Firecrawl requests past this reported spend (default: %(default)s).",
    )
    source.add_argument(
        "--exclude_pages",
        type=Path,
        action="append",
        default=[],
        help="A pages.jsonl whose pages to drop, so this set shares no page with it (fresh items); repeatable.",
    )
    source.add_argument("--url", action="append", default=[], help="A page to scrape; repeatable.")
    source.add_argument("--crawl", action="append", default=[], help="A site to crawl from this URL; repeatable.")
    source.add_argument("--search_limit", type=int, default=5, help="Results per query (default: %(default)s).")
    source.add_argument("--crawl_limit", type=int, default=20, help="Pages per crawl (default: %(default)s).")
    source.add_argument("--include_paths", nargs="+", default=None, help="Crawl only paths matching these regexes.")
    source.add_argument(
        "--pages",
        type=Path,
        default=None,
        help="Reuse a pages.jsonl from an earlier run instead of calling Firecrawl.",
    )
    generation = parser.add_argument_group("question writer (OpenAI-compatible)")
    generation.add_argument("--model", required=True, help="Model that writes the pairs, e.g. qwen/qwen4-35b-a3b.")
    generation.add_argument("--base_url", default=DEFAULT_OPENROUTER_BASE_URL, help="Default: %(default)s.")
    generation.add_argument(
        "--api_key_env", default=None, help="Key variable (default: OPENROUTER_API_KEY on OpenRouter's host)."
    )
    generation.add_argument("--pairs_per_passage", type=int, default=3, help="Default: %(default)s.")
    generation.add_argument("--max_concurrency", type=int, default=8, help="Default: %(default)s.")
    generation.add_argument(
        "--max_cost_usd",
        type=float,
        default=1.0,
        help="Stop sending requests past this reported spend (default: %(default)s).",
    )
    generation.add_argument(
        "--usd_per_million_tokens",
        type=float,
        nargs=2,
        metavar=("PROMPT", "COMPLETION"),
        default=None,
        help="Prices that count the spend on a host that reports no cost (any but OpenRouter); required there.",
    )
    output = parser.add_argument_group("output")
    output.add_argument("--output_dir", type=Path, required=True)
    output.add_argument("--passage_chars", type=int, default=3000, help="Passage size cap (default: %(default)s).")
    output.add_argument("--min_passage_chars", type=int, default=300, help="Default: %(default)s.")
    output.add_argument(
        "--passages_per_page",
        type=int,
        default=None,
        help="Ask the writer about only each page's first N passages, so a free tier's daily request cap spans the pages.",
    )
    output.add_argument("--test_size", type=float, default=0.1, help="Share of rows held out (default: %(default)s).")
    output.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.queries_file:
        lines = (line.strip() for line in args.queries_file.read_text().splitlines())
        args.search += [line for line in lines if line and not line.startswith("#")]
    if not (args.pages or args.search or args.url or args.crawl):
        parser.error("name pages to read: --search, --queries_file, --url, --crawl or --pages")
    if urlparse(args.base_url).hostname != "openrouter.ai" and args.usd_per_million_tokens is None:
        parser.error(f"{args.base_url} reports no cost, so --max_cost_usd needs --usd_per_million_tokens to count")
    return args


def _api_key(args: argparse.Namespace) -> str:
    variable = args.api_key_env or HOSTED_API_KEY_VARIABLES.get(urlparse(args.base_url).hostname or "", "")
    key = env_str(variable) if variable else None
    if not key:
        raise SystemExit(f"no key for {args.base_url}: set {variable or 'the variable --api_key_env names'}")
    return key


def _first_passages(passages: list[Passage], per_page: int) -> list[Passage]:
    taken: Counter[str] = Counter()
    kept = []
    for passage in passages:
        taken[passage.url] += 1
        if taken[passage.url] <= per_page:
            kept.append(passage)
    return kept


def _split_by_page(rows: list[dict], test_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Holds out whole source pages until ``test_size`` of the rows is reached, so no test answer sits in a train page."""
    urls = sorted({row["source_url"] for row in rows})
    random.Random(seed).shuffle(urls)
    held: set[str] = set()
    held_rows = 0
    for url in urls:
        if held_rows >= len(rows) * test_size:
            break
        held.add(url)
        held_rows += sum(row["source_url"] == url for row in rows)
    return [r for r in rows if r["source_url"] not in held], [r for r in rows if r["source_url"] in held]


def _drop_answer_leaks(train: list[dict], test: list[dict], min_overlap: float = 0.7) -> list[dict]:
    """Drops each train row that asks a test question again with the same answer: release notes repeat a fact across
    versions ("where can you file a bug?" on every Firefox page), which a page-disjoint split cannot see."""

    def words(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.casefold()))

    by_answer: dict[str, list[set[str]]] = {}
    for row in test:
        by_answer.setdefault(str(row["answer"]).casefold().strip(), []).append(words(row["question"]))

    def leaks(row: dict) -> bool:
        asked = words(row["question"])
        same = by_answer.get(str(row["answer"]).casefold().strip(), [])
        return any(len(asked & other) >= min_overlap * len(asked | other) for other in same)

    return [row for row in train if not leaks(row)]


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    configure_cli_logging()
    api_key = _api_key(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    if args.pages:
        pages = load_pages(args.pages)
    else:
        firecrawl = FirecrawlClient()
        pages, collected = collect_pages(
            firecrawl,
            queries=args.search,
            urls=args.url,
            crawls=args.crawl,
            search_limit=args.search_limit,
            crawl_limit=args.crawl_limit,
            include_paths=args.include_paths,
            tbs=args.tbs,
            max_credits=args.max_firecrawl_credits,
        )
        report["firecrawl_credits"] = firecrawl.credits_used
        report["firecrawl_skipped_over_budget"] = collected.skipped_over_budget
    excluded = {url_key(page.url) for path in args.exclude_pages for page in load_pages(path)}
    pages = [page for page in pages if url_key(page.url) not in excluded]
    if not args.pages:
        save_pages(args.output_dir / "pages.jsonl", pages)
    passages = split_passages(pages, max_chars=args.passage_chars, min_chars=args.min_passage_chars)
    if args.passages_per_page:
        passages = _first_passages(passages, args.passages_per_page)
    client = build_openai_client(base_url=args.base_url, api_key_override=api_key)
    rows, generation = asyncio.run(
        build_web_qa_rows(
            passages,
            client=client,
            model=args.model,
            pairs_per_passage=args.pairs_per_passage,
            max_concurrency=args.max_concurrency,
            max_cost_usd=args.max_cost_usd,
            usd_per_million_tokens=args.usd_per_million_tokens,
        )
    )
    train, test = _split_by_page(rows, args.test_size, args.seed)
    kept = _drop_answer_leaks(train, test)
    report["answer_leaks_dropped"] = len(train) - len(kept)
    train = kept
    save_jsonl(args.output_dir / "train.jsonl", train)
    save_jsonl(args.output_dir / "test.jsonl", test)
    held_out = {url_key(row["source_url"]) for row in test}
    save_pages(args.output_dir / "train_pages.jsonl", [page for page in pages if url_key(page.url) not in held_out])
    report |= {"pages": len(pages), "passages": len(passages), "train": len(train), "test": len(test)}
    report |= {"model": args.model, **asdict(generation)}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
