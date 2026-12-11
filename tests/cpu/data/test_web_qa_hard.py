#!/usr/bin/env python
"""``halo/data/web_qa_hard.py`` and ``build_hard_web_qa.py``: release facts quoted from a series' pages become items
whose gold span one page of the frozen web holds, a withheld release becomes a ``not stated`` item, a bridge chains two
releases, a fact another page restates is never asked, and the built splits share no release and no gold span."""

import json
import textwrap

import pytest

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import save_pages
from halo.data.web_qa_hard import NOT_STATED, build_hard_items, find_releases, iso_date, load_hard_spec
from scripts.before_training import build_hard_web_qa

_SPEC = """
questions:
  release_date: ["On what date was {product} {version} released?"]
  bundled_engine: ["Which engine version does {product} {version} bundle?"]
bridges:
  - source: widget
    fact: bundled_engine
    target: engine
    target_fact: release_date
    questions: ["On what date was the engine bundled in Widget {version} released?"]
series:
  widget:
    product: Widget
    split: train
    url: '^https://widget\\.dev/releases/v(?P<version>\\d+\\.\\d+\\.\\d+)$'
    facts:
      release_date: {pattern: 'Widget {version} released on (?P<value>[A-Z][a-z]+ \\d{1,2}, \\d{4})', value_type: date}
      bundled_engine: {pattern: 'bundles Engine (?P<value>\\d+\\.\\d+\\.\\d+)', value_type: version}
  engine:
    product: Engine
    split: train
    url: '^https://engine\\.dev/v(?P<version>\\d+\\.\\d+\\.\\d+)$'
    facts:
      release_date: {pattern: '\\[(?P<value>\\d{4}-\\d{2}-\\d{2})\\] Engine {version}', value_type: date}
  gadget:
    product: Gadget
    split: heldout
    url: '^https://gadget\\.dev/v(?P<version>\\d+\\.\\d+\\.\\d+)$'
    facts:
      release_date: {pattern: 'Gadget {version} shipped (?P<value>\\d{4}-\\d{2}-\\d{2})', value_type: date}
"""


def _widget(version: str, date: str, engine: str) -> WebPage:
    return WebPage(
        url=f"https://widget.dev/releases/v{version}",
        title=f"Widget {version}",
        markdown=f"# Widget {version}\n\nWidget {version} released on {date}.\n\nThis release bundles Engine {engine}.",
    )


def _engine(version: str, date: str) -> WebPage:
    return WebPage(
        url=f"https://engine.dev/v{version}", title=f"Engine {version}", markdown=f"[{date}] Engine {version}"
    )


def _gadget(version: str, date: str) -> WebPage:
    return WebPage(
        url=f"https://gadget.dev/v{version}",
        title=f"Gadget {version}",
        markdown=f"# Gadget\n\nGadget {version} shipped {date}",
    )


_PACK = [
    _widget("1.0.0", "March 3, 2024", "5.1.0"),
    _widget("1.0.1", "April 9, 2024", "5.1.2"),
    _widget("1.1.0", "June 21, 2024", "5.2.0"),
    _engine("5.1.0", "2024-02-01"),
    _engine("5.1.2", "2024-04-02"),
    _engine("5.2.0", "2024-06-01"),
    *(_gadget(f"2.0.{patch}", f"2024-0{patch + 1}-1{patch}") for patch in range(6)),
]


@pytest.fixture
def spec(tmp_path):
    path = tmp_path / "series.yaml"
    path.write_text(textwrap.dedent(_SPEC))
    return load_hard_spec(path)


def test_each_fact_becomes_an_item_whose_gold_span_its_page_states(spec):
    releases = find_releases(_PACK, spec, window=6000)
    items, web, _ = build_hard_items(releases, _PACK, spec, "train", seed=0, withheld_share=0.0)

    single = {(item["version"], item["kind"]): item for item in items if item["family"] == "single_hop"}
    assert single[("1.0.1", "release_date")]["answer"] == "2024-04-09"
    assert single[("1.0.1", "bundled_engine")]["answer"] == "5.1.2"
    assert single[("5.2.0", "release_date")]["answer"] == "2024-06-01"
    for item in items:
        page = next(page for page in web if page.url == item["source_url"])
        assert item["evidence"] in page.markdown
        assert item["question"] == item["prompt"][0]["content"]


def test_a_bridge_asks_for_the_target_release_fact_without_naming_the_target(spec):
    releases = find_releases(_PACK, spec, window=6000)
    items, _, _ = build_hard_items(releases, _PACK, spec, "train", seed=0, withheld_share=0.0)

    hop = next(item for item in items if item["family"] == "multi_hop" and item["version"] == "1.1.0")
    assert hop["question"] == "On what date was the engine bundled in Widget 1.1.0 released?"
    assert "5.2.0" not in hop["question"]
    assert (hop["answer"], hop["source_url"]) == ("2024-06-01", "https://engine.dev/v5.2.0")
    assert hop["hops"] == ["https://widget.dev/releases/v1.1.0", "https://engine.dev/v5.2.0"]


def test_a_withheld_release_is_off_the_web_and_its_items_are_not_stated(spec):
    releases = find_releases(_PACK, spec, window=6000)
    items, web, _ = build_hard_items(releases, _PACK, spec, "train", seed=0, withheld_share=1.0)

    assert not {page.url for page in web} & {
        page.url for page in _PACK if "widget" in page.url or "engine" in page.url
    }
    assert items and all(item["answer"] == NOT_STATED and item["evidence"] == "" for item in items)


def test_a_fact_another_page_states_is_never_asked(spec):
    restated = WebPage(url="https://blog.dev/roundup", title="Roundup", markdown="Widget 1.0.1 came out Apr. 9, 2024.")
    pack = [*_PACK, restated]
    releases = find_releases(pack, spec, window=6000)
    items, _, skipped = build_hard_items(releases, pack, spec, "train", seed=0, withheld_share=0.0)

    asked = {(item["version"], item["kind"]) for item in items}
    assert ("1.0.1", "release_date") not in asked
    assert ("1.0.0", "release_date") in asked
    assert skipped["stated_elsewhere:widget"] == 1


def test_a_withheld_release_another_page_dates_under_a_v_prefix_is_never_asked(spec):
    index = WebPage(url="https://blog.dev/index", title="Blog", markdown="- [Apr 9, 2024 **Widget v1.0.1** Release]")
    pack = [*_PACK, index]
    releases = find_releases(pack, spec, window=6000)
    items, _, skipped = build_hard_items(releases, pack, spec, "train", seed=0, withheld_share=1.0)

    assert ("1.0.1", "release_date") not in {(item["version"], item["kind"]) for item in items}
    assert skipped["stated_elsewhere:widget"] >= 1


def test_the_same_seed_gives_the_same_items_and_another_seed_withholds_others(spec):
    releases = find_releases(_PACK, spec, window=6000)
    first = build_hard_items(releases, _PACK, spec, "heldout", seed=3, withheld_share=0.5)
    again = build_hard_items(releases, _PACK, spec, "heldout", seed=3, withheld_share=0.5)
    other = build_hard_items(releases, _PACK, spec, "heldout", seed=4, withheld_share=0.5)

    assert first[0] == again[0] and first[1] == again[1]
    assert {page.url for page in first[1]} != {page.url for page in other[1]}


def test_a_minor_version_fact_with_questions_is_refused(tmp_path):
    path = tmp_path / "series.yaml"
    path.write_text(
        "questions: {python_min: ['Which Python does {product} {version} need?']}\n"
        "series: {lib: {product: Lib, split: train, url: 'lib/(?P<version>.+)', "
        "facts: {python_min: {pattern: 'Python (?P<value>3\\.\\d+)', value_type: minor}}}}\n"
    )

    with pytest.raises(ValueError, match="minor-version facts"):
        load_hard_spec(path)


@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("Oct. 7, 2024", "2024-10-07"),
        ("June 24th, 2025", "2025-06-24"),
        ("24 Jun 2025", "2025-06-24"),
        ("Sept. 6, 2022", "2022-09-06"),
    ],
)
def test_iso_date_reads_the_written_forms_release_pages_use(text, iso):
    assert iso_date(text) == iso


@pytest.mark.parametrize("text", ["Feb 30, 2024", "2024", "soon"])
def test_iso_date_refuses_what_is_not_one_real_date(text):
    with pytest.raises(ValueError):
        iso_date(text)


def test_the_built_splits_share_no_release_and_each_eval_web_holds_its_gold_spans(spec, tmp_path):
    (tmp_path / "series.yaml").write_text(textwrap.dedent(_SPEC))
    save_pages(tmp_path / "pack.jsonl", _PACK)
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps({"question": "When was Gadget 2.0.4 released?"}) + "\n")
    out = tmp_path / "hard"

    build_hard_web_qa.main(
        ["--pack", str(tmp_path / "pack.jsonl"), "--spec", str(tmp_path / "series.yaml"), "--output_dir", str(out)]
        + ["--splits", "train", "heldout", "--count", "50", "50", "50", "--withheld_share", "0", "--workers", "1"]
        + ["--max_direct_share", "1", "1", "1", "--max_first_url_share", "1", "--avoid", str(old)]
    )

    train = [json.loads(line) for line in (out / "train.jsonl").open()]
    heldout = [json.loads(line) for line in (out / "test.jsonl").open()]
    report = json.loads((out / "report.json").read_text())
    assert train and heldout
    assert not {item["version"] for item in heldout} & {item["version"] for item in train}
    assert "2.0.4" not in {item["version"] for item in heldout}
    assert report["splits"]["heldout"]["dropped"]["overlap_release_named_earlier"] == 1
    pages = {json.loads(line)["url"]: json.loads(line)["markdown"] for line in (out / "pages.jsonl").open()}
    for item in heldout:
        assert item["evidence"] in pages[item["source_url"]]
        assert {"first_url", "first_read_has_evidence", "subfamily", "hop_queries"} <= item.keys()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
