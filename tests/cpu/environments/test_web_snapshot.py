#!/usr/bin/env python
"""The frozen web: ``web_search`` ranks a saved page set with BM25 and ``read_page`` serves a saved page, both in the
live tools' formats and schemas, so a policy trained offline runs on the live web unchanged."""

import json
from pathlib import Path

import pytest

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import save_pages
from halo.environments.tools.toolsets import build_page_tools, build_search_tools, build_snapshot_tools
from halo.environments.tools.web_pages import render_page
from halo.environments.tools.web_snapshot import load_web_snapshot, url_key

_PAGES = [
    WebPage(
        url="https://en.wikipedia.org/wiki/Eiffel_Tower",
        title="Eiffel Tower",
        markdown="# Eiffel Tower\n\nA landmark in Paris.\n\nThe tower was constructed from 1887 to 1889 as the entrance "
        "arch to the World's Fair.",
    ),
    WebPage(
        url="https://en.wikipedia.org/wiki/Lyon",
        title="Lyon",
        markdown="# Lyon\n\nLyon is the third-largest city of France, known for its cuisine.",
    ),
    WebPage(
        url="https://www.example.org/towers/",
        title="Towers of the world",
        markdown="# Towers\n\nA list of towers by height." + " filler" * 2000,
    ),
]


@pytest.fixture
def pages_file(tmp_path):
    save_pages(tmp_path / "pages.jsonl", _PAGES)
    load_web_snapshot.cache_clear()
    return str(tmp_path / "pages.jsonl")


def test_search_ranks_the_page_that_matches_the_query_first_and_quotes_its_best_paragraph(pages_file):
    hits = load_web_snapshot(pages_file).search("when was the eiffel tower constructed", max_results=2)

    assert len(hits) == 2
    assert hits[0] == {
        "title": "Eiffel Tower",
        "url": "https://en.wikipedia.org/wiki/Eiffel_Tower",
        "snippet": "The tower was constructed from 1887 to 1889 as the entrance arch to the World's Fair.",
    }


def test_search_with_no_matching_term_finds_nothing(pages_file):
    tool = build_snapshot_tools(pages_file).get("web_search")

    assert tool.execute(query="zzzz qqqq") == "No results found."


def test_read_page_renders_a_saved_page_as_the_live_tool_does_and_finds_it_under_any_spelling(pages_file):
    tool = build_snapshot_tools(pages_file).get("read_page")

    text = tool.execute(url="http://example.org/towers#top", max_chars=40)

    assert text == render_page(_PAGES[2], 40)
    assert text.startswith("# Towers of the world\nURL: https://www.example.org/towers/\n\n# Towers")
    assert text.endswith(f"[page cut at 40 of {len(_PAGES[2].markdown)} characters]")


def test_read_page_of_a_url_outside_the_snapshot_fails_the_call(pages_file):
    tool = build_snapshot_tools(pages_file).get("read_page")

    with pytest.raises(LookupError, match="not in the web snapshot"):
        tool.execute(url="https://en.wikipedia.org/wiki/Paris")


def test_the_snapshot_tools_declare_the_live_tools_schemas(pages_file):
    live = build_search_tools().to_openai_tools() + build_page_tools().to_openai_tools()

    assert build_snapshot_tools(pages_file).to_openai_tools() == live


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://www.Example.org/a/b/?q=1#frag", "example.org/a/b?q=1"),
        ("http://example.org/a/b", "example.org/a/b"),
        ("example.org/a/b/", "example.org/a/b"),
    ],
)
def test_url_key_folds_scheme_www_case_slash_and_fragment(url, key):
    assert url_key(url) == key


def test_a_snapshot_page_list_round_trips_through_jsonl(pages_file):
    rows = [json.loads(line) for line in (Path(pages_file)).read_text().splitlines()]

    assert [row["url"] for row in rows] == [page.url for page in _PAGES]


def test_search_breaks_score_ties_by_page_order_and_quotes_each_page_once(tmp_path):
    twins = [
        WebPage(url=f"https://example.org/{name}", title="Notes", markdown="alpha beta\n\nalpha beta")
        for name in ("first", "second", "third")
    ]
    save_pages(tmp_path / "twins.jsonl", twins)
    load_web_snapshot.cache_clear()

    hits = load_web_snapshot(str(tmp_path / "twins.jsonl")).search("alpha", max_results=5)

    assert [hit["url"] for hit in hits] == [page.url for page in twins]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
