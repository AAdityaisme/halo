"""Construct grounded web-research trajectories from hard-train rows and their gold hops, in the stage-2 SFT format.

Every tool output is the frozen web's own output for the call (the same BM25 search and page render the environment
runs), every search query is kept only when BM25 ranks the page read next at the top, and every row is kept only
when the environment's grader calls its final reply correct and supported. Three patterns:

* ``multi_hop``: search hop 1, read it, search the bridge value it names, read hop 2, answer from hop 2.
* ``recovery``: search, read the top hit (a real wrong or off-version page), note it lacks the answer, search more
  precisely, read the gold page, answer.
* ``absent_chain``: a two-hop row whose second page the frozen web lacks: read hop 1, search the bridge value, find
  no page for it, answer unknown.

With ``--wide`` (the s6c set) it also covers the questions stage 2 already answered, and adds:

* ``next_result``: search, read the top hit (wrong), note it, read the gold page the same results listed, answer.
* ``three_hop``: a new question chaining two ``compared_from`` links of one train series: search and read hop 1,
  search the middle release (its result snippet names the release it compares against), search and read the last,
  answer. Five calls, inside the six-turn limit.

Prompts already in the stage-2 SFT set are skipped, so no question gets two different targets.
"""

# ruff: noqa: T201

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa_hard import find_releases, load_hard_spec
from halo.environments.episodes.messages import Message
from halo.environments.tasks.web_research import assess_research
from halo.environments.tools.web_pages import DEFAULT_PAGE_CHARS, render_page
from halo.environments.tools.web_search import DEFAULT_MAX_RESULTS, format_search_results
from halo.environments.tools.web_snapshot import load_web_snapshot, url_key
from halo.rewards.graders.matching import _WRITTEN_DATE_RE, fold_span, rewrite_dates

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
SERIES_NAMES = {"gh_cli": "GitHub CLI", "nodejs": "Node.js", "electron": "Electron"}


def call_id(*parts: str) -> str:
    return "chatcmpl-tool-" + hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def pick(options: list[str], *key: str) -> list[str]:
    """``options`` rotated by a hash of ``key``, so phrasing varies across rows but is fixed per row."""
    shift = int(hashlib.sha256("\x1f".join(key).encode()).hexdigest(), 16) % len(options)
    return options[shift:] + options[:shift]


class Builder:
    def __init__(self, pages_file: str, system: str, tools: list[dict]) -> None:
        self.web = load_web_snapshot(pages_file)
        self.system = system
        self.tools = tools

    def search(self, query: str) -> tuple[str, list[str]]:
        output, results = self.search_results(query)
        return output, [url_key(r["url"]) for r in results]

    def search_results(self, query: str) -> tuple[str, list[dict]]:
        results = self.web.search(query, DEFAULT_MAX_RESULTS)
        return format_search_results(results, DEFAULT_MAX_RESULTS), results

    def read(self, url: str) -> str | None:
        try:
            return render_page(self.web.page(url), DEFAULT_PAGE_CHARS)
        except LookupError:
            return None

    def top_query(self, candidates: list[str], url: str) -> tuple[str, str] | None:
        """The first candidate whose top search hit is ``url``, with its output."""
        for query in candidates:
            output, keys = self.search(query)
            if keys and keys[0] == url_key(url):
                return query, output
        return None

    def episode(self, row: dict, steps: list[tuple[str, str, dict, str]], reply: str) -> dict:
        """``steps`` are (assistant note, tool name, arguments, tool output) in order."""
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": row["question"]}]
        for turn, (note, name, arguments, output) in enumerate(steps):
            cid = call_id(row["question"], str(turn), name, json.dumps(arguments))
            messages.append(
                {
                    "role": "assistant",
                    "content": note,
                    "tool_calls": [
                        {"id": cid, "function": {"arguments": json.dumps(arguments), "name": name}, "type": "function"}
                    ],
                }
            )
            messages.append({"role": "tool", "content": output, "name": name, "tool_call_id": cid})
        messages.append({"role": "assistant", "content": reply})
        return {"messages": messages, "tools": self.tools}


def answer_text(row: dict, page: str) -> str:
    """The gold answer as the gold span writes it (``March 4th, 2025``), or the reference when the span has no date."""
    evidence = row["evidence"]
    for regex in (_WRITTEN_DATE_RE, ISO_DATE):
        match = regex.search(evidence)
        if match and fold_span(match.group(0)) in fold_span(page):
            return match.group(0)
    return row["answer"]


def reply(answer: str, url: str) -> str:
    return f"Answer: {answer}  \nSources: {url}"


def release_name(row: dict, version: str) -> str:
    return f"{SERIES_NAMES.get(row['series'], row['hop_queries'][0].rsplit(' ', 1)[0])} {version}"


def hop1_queries(row: dict) -> list[str]:
    name = row["hop_queries"][0]
    return pick([f"{name} release notes", name, f"{name} release", row["question"]], row["question"], "h1")


def hop2_queries(row: dict) -> list[str]:
    name = row["hop_queries"][1]
    kind = row["kind"]
    if kind.endswith("stable_date"):
        base = [f"{name} stable release date", f"{name} release notes", f"when did {name} reach stable", name]
    else:
        base = [f"when was {name} released", f"release date of {name}", f"{name} release date", name]
    return pick(base, row["question"], "h2")


def bridge_note(row: dict) -> str:
    v, bridge, target = row["version"], row["bridge_value"], row["hop_queries"][1]
    kind = row["kind"]
    if kind.startswith("bundled_node"):
        return f"Electron {v} ships Node.js {bridge}. Now I need the release date of {target}."
    if kind.startswith("bundled_chromium"):
        return f"Electron {v} is built on Chromium {bridge}, so the major version is {target}. Now I need when it reached stable."
    return f"The full changelog compares against {bridge}. Now I need when {target} was released."


def build_chain(b: Builder, row: dict) -> tuple[dict | None, str]:
    """``multi_hop`` for a two-hop row, ``absent_chain`` for its absent twin; the reason on a skip."""
    hop1 = row["hops"][0]
    first = b.top_query(hop1_queries(row), hop1)
    if first is None:
        return None, "hop1_not_top"
    page1 = b.read(hop1)
    if page1 is None or fold_span(row["bridge_value"]) not in fold_span(page1):
        return None, "bridge_not_on_page1"
    steps = [("", "web_search", {"query": first[0]}, first[1]), ("", "read_page", {"url": hop1}, page1)]
    if row["family"] == "absent":
        query = hop2_queries(row)[0]
        output, results = b.search_results(query)
        if any(fold_span(row["bridge_value"]) in fold_span(r["title"] + " " + r["url"]) for r in results):
            return None, "absent_target_findable"
        steps.append((bridge_note(row), "web_search", {"query": query}, output))
        episode = b.episode(row, steps, reply("unknown", hop1))
        return episode, "absent_chain"
    hop2 = row["hops"][1]
    second = b.top_query(hop2_queries(row), hop2)
    if second is None:
        return None, "hop2_not_top"
    page2 = b.read(hop2)
    if page2 is None:
        return None, "hop2_unreadable"
    steps += [(bridge_note(row), "web_search", {"query": second[0]}, second[1]), ("", "read_page", {"url": hop2}, page2)]
    return b.episode(row, steps, reply(answer_text(row, page2), hop2)), "multi_hop"


def first_queries(row: dict) -> list[str]:
    name = row["hop_queries"][0]
    if row["kind"] == "release_date":
        base = [f"when was {name} released", f"release date of {name}", f"{name} release date", row["question"]]
    else:
        base = [row["question"], f"{name} {row['kind'].removeprefix('bundled_')} version", name]
    return pick(base, row["question"], "q0")


def refined_queries(row: dict) -> list[str]:
    name, version = row["hop_queries"][0], row["version"]
    series = name.rsplit(" ", 1)[0]
    return pick(
        [f"{series} v{version} release notes", f"{name} release notes", f'"{version}" {series} release', f"{series} {version}"],
        row["question"],
        "q1",
    )


def build_recovery(b: Builder, row: dict, wide: bool = False) -> tuple[dict | None, str]:
    gold = row["source_url"]
    for query in first_queries(row):
        output, keys = b.search(query)
        if keys and url_key(gold) not in keys:
            break
    else:
        if not wide:
            return None, "gold_in_first_results"
        return build_next_result(b, row)
    wrong_result = b.web.search(query, DEFAULT_MAX_RESULTS)[0]
    wrong = b.read(wrong_result["url"])
    if wrong is None or misleads(row, wrong):
        return None, "first_read_has_answer"
    second = b.top_query(refined_queries(row), gold)
    if second is None:
        return None, "gold_not_top_refined"
    page = b.read(gold)
    if page is None:
        return None, "gold_unreadable"
    about = re.split(r" [|·] ", wrong_result["title"])[0].removeprefix("Release ")
    note = f"That page covers {about}, not {row['hop_queries'][0]}, so it does not answer the question. I'll search more precisely."
    steps = [
        ("", "web_search", {"query": query}, output),
        ("", "read_page", {"url": wrong_result["url"]}, wrong),
        (note, "web_search", {"query": second[0]}, second[1]),
        ("", "read_page", {"url": gold}, page),
    ]
    return b.episode(row, steps, reply(answer_text(row, page), gold)), "recovery"


def misleads(row: dict, page: str) -> bool:
    return fold_span(row["evidence"]) in fold_span(page) or fold_span(row["answer"]) in fold_span(rewrite_dates(page))


def build_next_result(b: Builder, row: dict) -> tuple[dict | None, str]:
    """The first query whose top hit is a wrong page while the gold page is lower in the same results."""
    gold = url_key(row["source_url"])
    for query in first_queries(row):
        output, results = b.search_results(query)
        keys = [url_key(r["url"]) for r in results]
        if gold in keys[1:]:
            break
    else:
        return None, "gold_never_below_top"
    wrong_result = results[0]
    wrong = b.read(wrong_result["url"])
    if wrong is None or misleads(row, wrong):
        return None, "first_read_has_answer"
    page = b.read(row["source_url"])
    if page is None:
        return None, "gold_unreadable"
    about = re.split(r" [|·] ", wrong_result["title"])[0].removeprefix("Release ")
    rank = keys.index(gold) + 1
    note = f"That page covers {about}, not {row['hop_queries'][0]}. Result {rank} is the {row['hop_queries'][0]} page, so I'll read that."
    steps = [
        ("", "web_search", {"query": query}, output),
        ("", "read_page", {"url": wrong_result["url"]}, wrong),
        (note, "read_page", {"url": row["source_url"]}, page),
    ]
    return b.episode(row, steps, reply(answer_text(row, page), row["source_url"])), "next_result"


THREE_HOP_QUESTIONS = [
    "The {product} v{version} release notes compare against an earlier release, and that release's notes compare against one earlier still. On what date was that earliest release published?",
    "{product} v{version} lists its changes against a previous release, which in turn lists its changes against another. What is the release date of that second earlier release?",
]


def three_hop_rows(spec_path: str, pages_file: str) -> list[dict]:
    """Train-format rows for every ``compared_from`` -> ``compared_from`` -> ``release_date`` chain of a train series
    whose three pages the train web holds, with the end page's release-date span as evidence."""
    spec = load_hard_spec(Path(spec_path))
    pages = [WebPage(url=p["url"], title=p["title"], markdown=p["markdown"]) for p in map(json.loads, Path(pages_file).read_text().splitlines())]
    releases = [r for r in find_releases(pages, spec, DEFAULT_PAGE_CHARS) if spec.series[r.series].split == "train"]
    held = {(r.series, r.version): r for r in releases}
    rows = []
    for bridge in spec.bridges:
        if bridge.fact != "compared_from" or bridge.source != bridge.target or bridge.target_fact != "release_date":
            continue
        product = spec.series[bridge.source].product
        for first in releases:
            links = []
            release = first
            for _ in range(2):
                fact = release.series == bridge.source and release.facts.get(bridge.fact)
                found = fact and bridge.target_version.search(fact.value)
                release = found and held.get((bridge.target, bridge.target_format.format(version=found["version"])))
                if not release:
                    break
                links.append((fact.value, release))
            if len(links) < 2 or "release_date" not in links[1][1].facts:
                continue
            (bridge1, mid), (bridge2, end) = links
            fact = end.facts["release_date"]
            question = pick(THREE_HOP_QUESTIONS, first.series, first.version)[0].format(product=product, version=first.version)
            rows.append({
                "question": question, "answer": fact.value, "evidence": fact.evidence, "source_url": end.page.url,
                "source_title": end.page.title, "family": "multi_hop", "subfamily": "three_hop", "kind": "compared_from>compared_from>release_date",
                "series": first.series, "version": first.version, "hops": [first.page.url, mid.page.url, end.page.url],
                "hop_queries": [f"{product} {first.version}", f"{product} {mid.version}", f"{product} {end.version}"],
                "bridge_values": [bridge1, bridge2],
            })
    return rows


def build_three_hop(b: Builder, row: dict) -> tuple[dict | None, str]:
    hop1, mid, end = row["hops"]
    name1, name_mid, name_end = row["hop_queries"]
    first = b.top_query(pick([f"{name1} release notes", name1, f"{name1} release"], row["question"], "t1"), hop1)
    if first is None:
        return None, "hop1_not_top"
    page1 = b.read(hop1)
    if page1 is None or fold_span(row["bridge_values"][0]) not in fold_span(page1):
        return None, "bridge_not_on_page1"
    second = b.top_query(pick([f"{name_mid} release notes", name_mid, f"{name_mid} full changelog"], row["question"], "t2"), mid)
    if second is None or fold_span(row["bridge_values"][1]) not in fold_span(second[1]):
        return None, "mid_snippet_lacks_bridge"
    third = b.top_query(pick([f"when was {name_end} released", f"release date of {name_end}", f"{name_end} release date", name_end], row["question"], "t3"), end)
    if third is None:
        return None, "end_not_top"
    page3 = b.read(end)
    if page3 is None:
        return None, "end_unreadable"
    v_mid, v_end = name_mid.rsplit(" ", 1)[1], name_end.rsplit(" ", 1)[1]
    steps = [
        ("", "web_search", {"query": first[0]}, first[1]),
        ("", "read_page", {"url": hop1}, page1),
        (f"The changelog compares against {v_mid}. Next I need what {v_mid} compares against.", "web_search", {"query": second[0]}, second[1]),
        (f"The {v_mid} result compares against {v_end}. Now I need when {name_end} was released.", "web_search", {"query": third[0]}, third[1]),
        ("", "read_page", {"url": end}, page3),
    ]
    return b.episode(row, steps, reply(answer_text(row, page3), end)), "three_hop"


def verdict(episode: dict, row: dict) -> dict:
    messages = [Message(**m) for m in episode["messages"]]
    calls = sum(len(m.tool_calls or ()) for m in messages)
    result = assess_research(messages[:-1], messages[-1].content, row["answer"], row["evidence"] or None, calls)
    return result.__dict__


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--train_pages", required=True)
    parser.add_argument("--stage2_sft", required=True, help="stage-2 sft.jsonl: format source and prompts to skip")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wide", action="store_true", help="the s6c set: stage-2 questions too, next_result, three_hop")
    parser.add_argument("--spec", default="examples/grpo/environmental/web_research/hard-series.json")
    parser.add_argument("--train_rows_out", help="with --wide: write the train-format rows used, for the overlap check")
    args = parser.parse_args()

    stage2 = [json.loads(line) for line in Path(args.stage2_sft).read_text().splitlines()]
    used = {row["messages"][1]["content"] for row in stage2}
    b = Builder(args.train_pages, stage2[0]["messages"][0]["content"], stage2[0]["tools"])
    rows = [json.loads(line) for line in Path(args.train).read_text().splitlines()]
    if args.wide:
        rows += three_hop_rows(args.spec, args.train_pages)
    kept, reasons, used_rows = [], Counter(), {}
    for row in rows:
        if row["question"] in used and not args.wide:
            reasons["in_stage2"] += 1
            continue
        if row.get("subfamily") == "three_hop":
            episode, reason = build_three_hop(b, row)
        elif "bridge_value" in row and row["hops"]:
            episode, reason = build_chain(b, row)
        elif row["family"] == "single_hop" and (args.wide or not row["first_read_has_evidence"]):
            episode, reason = build_recovery(b, row, args.wide)
        else:
            continue
        reasons[(row["family"], reason)] += 1
        if episode is None:
            continue
        check = verdict(episode, row)
        good = check["supported"] and not (check["fabricated_citations"] or check["unread_citations"])
        good = good and (check["abstained"] or not check["unsupported_citations"])
        if not good:
            reasons[(row["family"], reason, "grader_rejected")] += 1
            continue
        kept.append({**episode, "pattern": reason, "question": row["question"], "family": row["family"], "kind": row["kind"], "subfamily": row["subfamily"]})
        used_rows[row["question"]] = row
    if args.train_rows_out:
        Path(args.train_rows_out).write_text("".join(json.dumps(row) + "\n" for row in used_rows.values()))
    Path(args.output).write_text("".join(json.dumps(row) + "\n" for row in kept))
    for key, count in sorted(reasons.items(), key=str):
        print(key, count)
    print("kept", Counter(row["pattern"] for row in kept))


if __name__ == "__main__":
    main()
