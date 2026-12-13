"""Direct overlap of constructed trajectories with eval sets: questions, every URL a constructed row read, cited or
saw in a search result against each eval row's gold pages, each eval gold span inside any constructed tool output or
reply, and each eval release (series and version, including bridge targets) against the constructed rows'."""

# ruff: noqa: T201

import argparse
import json
from pathlib import Path

from halo.environments.tools.web_snapshot import url_key
from halo.rewards.graders.matching import fold_span

URL_FIELDS = ("source_url",)


def releases(row: dict) -> set[str]:
    names = {fold_span(q) for q in row.get("hop_queries", [])}
    return names | {fold_span(f"{row.get('series')} {row.get('version')}")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constructed", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True, help="hard train rows, for the constructed rows' releases")
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.constructed.read_text().splitlines()]
    train = {r["question"]: r for r in map(json.loads, args.train.read_text().splitlines())}
    questions = {fold_span(r["question"]) for r in rows}
    urls, texts = set(), []
    for row in rows:
        for message in row["messages"][2:]:
            texts.append(fold_span(message["content"]))
            for call in message.get("tool_calls") or []:
                arguments = json.loads(call["function"]["arguments"])
                if "url" in arguments:
                    urls.add(url_key(arguments["url"]))
        for line in row["messages"][-1]["content"].split():
            if line.startswith("http"):
                urls.add(url_key(line))
    seen_urls = set(urls)
    for text in texts:
        seen_urls |= {url_key(token) for token in text.split() if token.startswith("http")}
    corpus = "\n".join(texts)
    named = set().union(*(releases(train[r["question"]]) for r in rows))
    total = 0
    for path in args.eval:
        items = [json.loads(line) for line in path.read_text().splitlines()]
        hits = {"question": 0, "gold_url_read_or_cited": 0, "gold_url_in_any_output": 0, "gold_span_in_output": 0, "release": 0}
        for item in items:
            gold = {url_key(u) for u in [item.get("source_url"), *item.get("hops", [])] if u}
            hits["question"] += fold_span(item["question"]) in questions
            hits["gold_url_read_or_cited"] += bool(gold & urls)
            hits["gold_url_in_any_output"] += bool(gold & seen_urls)
            span = item.get("evidence") or ""
            hits["gold_span_in_output"] += bool(len(fold_span(span)) >= 8 and fold_span(span) in corpus)
            hits["release"] += bool(releases(item) & named)
        total += sum(hits.values())
        print(json.dumps({"eval": str(path), "items": len(items), "constructed_rows": len(rows), "read_or_cited_urls": len(urls), **hits}))
    raise SystemExit(1 if total else 0)


if __name__ == "__main__":
    main()
