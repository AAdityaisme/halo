#!/usr/bin/env python
"""The contamination check between training data and eval items: a gold span or question a training row repeats,
exactly or nearly, and a gold span a training page states are found; a shared date or a shared answer alone is not."""

import pytest

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa_overlap import find_overlaps, find_short_spans

SPAN = "Python 3.14.5 contains around 154 bugfixes, build improvements and documentation changes since 3.14.4"
ITEM = {"question": "How many changes does Python 3.14.5 contain?", "answer": "around 154", "evidence": SPAN}


def _row(question="What is new?", answer="x", evidence="Nothing in common with the eval item at all here"):
    return {"question": question, "answer": answer, "evidence": evidence}


@pytest.mark.parametrize(
    ("train", "kind"),
    [
        (_row(evidence=f"Release notes: **{SPAN}**, says the [blog](https://blog.python.org)."), "span"),
        (_row(evidence=SPAN.replace("since 3.14.4", "since the previous release")), "span"),
        (_row(question="How many changes does Python 3.14.5 contain?", answer="Around 154"), "question"),
        (_row(question="How many changes does Python 3.14.5 contain?", answer="around 210"), "question"),
        (_row(question="How many bugfixes does Python 3.14.5 contain?", answer="around 154"), "question"),
    ],
    ids=[
        "span-inside-markdown",
        "near-duplicate-span",
        "same-question",
        "same-question-other-answer",
        "reworded-question-same-answer",
    ],
)
def test_a_training_row_that_repeats_an_eval_item_is_found(train, kind):
    [overlap] = find_overlaps([train], [ITEM])

    assert (overlap.kind, overlap.eval_index, overlap.train) == (kind, 0, "0")


@pytest.mark.parametrize(
    "train",
    [
        _row(question="When did Chrome 155 ship?", answer="October 6, 2026", evidence="October 6, 2026"),
        _row(question="How many CVEs were fixed in 3.14.5?", answer="around 154"),
    ],
    ids=["same-short-date", "same-answer-other-question"],
)
def test_a_shared_date_or_a_shared_answer_alone_is_no_overlap(train):
    item = {"question": "When was Next.js 16.4 released?", "answer": "October 6, 2026", "evidence": "October 6, 2026"}

    assert find_overlaps([train], [ITEM, item]) == []


def test_a_training_page_that_states_an_eval_span_is_found_and_one_holding_only_the_answer_is_not():
    pages = [
        WebPage(url="https://mirror.example/py", title="Mirror", markdown=f"# News\n\n{SPAN}. More text follows."),
        WebPage(url="https://other.example/a", title="Other", markdown="Around 154 people attended the meetup."),
    ]

    [overlap] = find_overlaps([], [ITEM], pages)

    assert (overlap.kind, overlap.train) == ("page", "https://mirror.example/py")


def test_a_short_gold_span_on_a_training_page_is_reported_apart_and_not_as_an_overlap():
    item = {"question": "When was Django 6.0.9 released?", "answer": "October 6, 2026", "evidence": "October 6, 2026"}
    pages = [
        WebPage(url="https://blog.example/a", title="A", markdown="Posted **October 6, 2026** by the team."),
        WebPage(url="https://blog.example/b", title="B", markdown="Posted October 16, 2026."),
    ]

    assert find_overlaps([], [item, ITEM], pages) == []
    [short] = find_short_spans([item, ITEM], pages)
    assert (short.kind, short.eval_index, short.train) == ("short_span", 0, "https://blog.example/a")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
