#!/usr/bin/env python
"""The credential-free item generator: a seed and a page pack give the same items and frozen web every time, each item
answerable from a gold span its page states, never from a sentence a training page or a second pack page repeats."""

import pytest

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa_cloze import NOT_STATED, build_cloze_items
from halo.environments.tasks.web_research import page_supports
from halo.rewards.graders.matching import fold_span

BOILERPLATE = "Save and categorize content based on your preferences, as described on 12 pages."


def _page(index: int) -> WebPage:
    return WebPage(
        url=f"https://docs.example{index}.org/release/{index}",
        title=f"Tool {index} release notes",
        markdown=(
            f"# Tool {index}\n\n{BOILERPLATE}\n\n"
            f"Tool {index}.{index + 2}.1 was released on [March {index + 3}, 2026](https://x.org/{index}) by the team.\n"
            f"- This release fixes {index * 7 + 30} bugs reported by users across the **Linux** and macOS builds.\n"
            f"| table | {index * 11} | rows |\n"
            f"Thanks to the contributors in #{index + 900} and in pull request #{index + 950} this month.\n"
            f"also continues the earlier list of {index + 40} fixes and more.\n"
        ),
    )


PACK = [_page(index) for index in range(1, 9)]


def test_a_seed_gives_the_same_items_and_web_and_another_seed_draws_differently():
    first = build_cloze_items(PACK, seed=3, count=6)
    again = build_cloze_items(PACK, seed=3, count=6)
    other = build_cloze_items(PACK, seed=4, count=6)

    assert first == again
    assert [row["question"] for row in first[0]] != [row["question"] for row in other[0]]


def test_every_item_is_answerable_from_its_gold_span_on_a_page_of_its_frozen_web():
    rows, pages = build_cloze_items(PACK, seed=1, count=10)
    web = {page.url: page.markdown for page in pages}

    assert len(rows) == 10
    for row in rows:
        assert fold_span(row["answer"]) not in fold_span(row["question"])
        assert fold_span(row["answer"]) in fold_span(row["evidence"])
        assert page_supports(web[row["source_url"]], row["answer"], row["evidence"], row["question"])


def test_a_sentence_a_training_page_or_a_second_pack_page_states_is_never_an_item():
    training = WebPage(url="https://train.example/a", title="Train", markdown=PACK[0].markdown)

    rows, _ = build_cloze_items(PACK, seed=1, count=50, exclude_pages=[training])

    spans = {fold_span(row["evidence"]) for row in rows}
    assert rows and not any("tool 1." in span or "save and categorize" in span for span in spans)
    assert not any("|" in row["evidence"] or not row["evidence"][0].isupper() for row in rows)
    assert not any(row["answer"].startswith("9") for row in rows)


def test_items_drawn_before_are_not_drawn_again():
    earlier, _ = build_cloze_items(PACK, seed=1, count=6)

    later, _ = build_cloze_items(PACK, seed=2, count=50, exclude_items=earlier)

    assert later and not {row["evidence"] for row in earlier} & {row["evidence"] for row in later}


@pytest.mark.parametrize("share", [1.0])
def test_an_evidence_absent_item_has_no_span_and_its_page_is_withheld_from_the_web(share):
    rows, pages = build_cloze_items(PACK, seed=1, count=4, absent_share=share)

    urls = {page.url for page in pages}
    assert rows and all(row["answer"] == NOT_STATED and row["evidence"] == "" for row in rows)
    assert not urls & {row["source_url"] for row in rows}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
