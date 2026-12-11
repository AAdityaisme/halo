"""Overlap between training data and eval items, as a contamination check reads it: a gold span (``evidence``) or a
question a training row repeats, exactly or as a near duplicate of shared word n-grams, and a gold span a training page
states. Text is compared through :func:`fold_span`, so markdown and spacing hide no copy. A span too short to name a
fact (a bare date, a menu label) counts only through its question; :func:`find_short_spans` lists the pages stating
one, for a report to show apart."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from halo.data.sources.firecrawl import WebPage
from halo.rewards.graders.matching import fold_span

NGRAM = 8
NEAR_DUPLICATE_SHARE = 0.5
QUESTION_JACCARD = 0.7
MIN_SPAN_WORDS = 6

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Overlap:
    """``kind`` is ``span``, ``question``, ``page`` or ``short_span``; ``train`` the training row's index or the page's
    URL."""

    kind: str
    eval_index: int
    train: str
    score: float


@dataclass(frozen=True)
class _Text:
    folded: str
    words: tuple[str, ...]
    grams: frozenset[int]

    @classmethod
    def of(cls, text: str) -> "_Text":
        folded = fold_span(text)
        words = tuple(_WORD.findall(folded))
        grams = frozenset(hash(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1))
        return cls(" ".join(words), words, grams)


def _span_share(short: _Text, long: _Text) -> float:
    """The share of ``short``'s n-grams ``long`` has (1.0 when it holds ``short`` word for word); a span with fewer
    than :data:`NGRAM` words counts only word for word."""
    if len(short.words) < MIN_SPAN_WORDS:
        return 0.0
    if short.grams:
        return len(short.grams & long.grams) / len(short.grams)
    return float(f" {short.folded} " in f" {long.folded} ")


class PageIndex:
    """Pages, folded once, to ask which of them state a span."""

    def __init__(self, pages: Iterable[WebPage]) -> None:
        self._pages = [(page.url, _Text.of(page.markdown)) for page in pages]

    def holders(self, span: str) -> list[tuple[str, float]]:
        """The URL and share of every page that states ``span`` or a near duplicate of it."""
        text = _Text.of(span)
        shares = ((url, _span_share(text, page)) for url, page in self._pages)
        return [(url, share) for url, share in shares if share >= NEAR_DUPLICATE_SHARE]

    def verbatim_holders(self, span: str) -> list[str]:
        """The URL of every page holding ``span`` word for word, however short."""
        folded = _Text.of(span).folded
        return [url for url, page in self._pages if folded and f" {folded} " in f" {page.folded} "]


def _question_match(item: dict[str, Any], row: dict[str, Any]) -> float:
    asked, other = _Text.of(str(item["question"])), _Text.of(str(row["question"]))
    if asked.folded == other.folded:
        return 1.0
    if fold_span(str(item["answer"])) != fold_span(str(row["answer"])):
        return 0.0
    words, other_words = set(asked.words), set(other.words)
    return len(words & other_words) / len(words | other_words) if words | other_words else 0.0


def find_overlaps(
    train_rows: Iterable[dict[str, Any]], eval_rows: Iterable[dict[str, Any]], train_pages: Iterable[WebPage] = ()
) -> list[Overlap]:
    """Every (eval item, training row or page) pair that overlaps, eval items in order. Rows carry ``question``,
    ``answer`` and an optional gold span ``evidence``."""
    train_rows, eval_rows = list(train_rows), list(eval_rows)
    train_spans = [_Text.of(str(row.get("evidence") or "")) for row in train_rows]
    pages = PageIndex(train_pages)
    overlaps: list[Overlap] = []
    for index, item in enumerate(eval_rows):
        span = _Text.of(str(item.get("evidence") or ""))
        for row_index, (row, row_span) in enumerate(zip(train_rows, train_spans, strict=True)):
            short, long = sorted((span, row_span), key=lambda text: len(text.words))
            share = _span_share(short, long)
            if share >= NEAR_DUPLICATE_SHARE:
                overlaps.append(Overlap("span", index, str(row_index), share))
                continue
            share = _question_match(item, row)
            if share >= QUESTION_JACCARD:
                overlaps.append(Overlap("question", index, str(row_index), share))
        overlaps += [
            Overlap("page", index, url, share) for url, share in pages.holders(str(item.get("evidence") or ""))
        ]
    return overlaps


def find_short_spans(eval_rows: Iterable[dict[str, Any]], train_pages: Iterable[WebPage]) -> list[Overlap]:
    """Every (eval item, training page) pair where the page states the item's gold span word for word and the span has
    fewer than :data:`MIN_SPAN_WORDS` words, so :func:`find_overlaps` does not count it."""
    pages = PageIndex(train_pages)
    return [
        Overlap("short_span", index, url, 1.0)
        for index, item in enumerate(eval_rows)
        if len(_Text.of(str(item.get("evidence") or "")).words) < MIN_SPAN_WORDS
        for url in pages.verbatim_holders(str(item.get("evidence") or ""))
    ]


def summarize_overlaps(overlaps: Iterable[Overlap]) -> dict[str, Any]:
    """Counts a report prints: eval items overlapping (in all and by kind), training rows and pages involved."""
    overlaps = list(overlaps)
    kinds = sorted({overlap.kind for overlap in overlaps})
    return {
        "items": len({overlap.eval_index for overlap in overlaps}),
        "items_by_kind": {kind: len({o.eval_index for o in overlaps if o.kind == kind}) for kind in kinds},
        "train_rows": len({overlap.train for overlap in overlaps if overlap.kind in ("span", "question")}),
        "train_pages": len({overlap.train for overlap in overlaps if overlap.kind in ("page", "short_span")}),
    }
