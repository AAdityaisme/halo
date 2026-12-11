"""A frozen web: a pages file ``build_web_qa_dataset.py`` saved (``pages.jsonl``, ``train_pages.jsonl``), searched
with BM25 over paragraphs and read by URL. Rollouts and evals on it make no API call and see the same web on every
rerun."""

import functools
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import load_pages

SNIPPET_CHARS = 300
_BM25_K1 = 1.2
_BM25_B = 0.75
_TOKEN = re.compile(r"\w+")


def url_key(url: str) -> str:
    """The URL without scheme, ``www.``, fragment or trailing slash, host lowercased: the spellings one page goes by."""
    parts = urlsplit(url if "://" in url else f"//{url}")
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    return f"{host}{path}?{parts.query}" if parts.query else f"{host}{path}"


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class _Paragraph:
    page: WebPage
    text: str


class WebSnapshot:
    """BM25 over every paragraph, each indexed with its page's title; a page ranks by its best paragraph, which is
    also its snippet. Scores add up term by term over an inverted index, so a search touches only the paragraphs that
    hold a query term."""

    def __init__(self, pages: list[WebPage]):
        self._pages = {url_key(page.url): page for page in pages}
        self._paragraphs: list[_Paragraph] = []
        page_ids, lengths, postings = [], [], defaultdict(lambda: ([], []))
        for page_id, page in enumerate(self._pages.values()):
            title = _tokens(page.title)
            for text in (part.strip() for part in page.markdown.split("\n\n")):
                if words := _tokens(text):
                    for term, count in Counter(title + words).items():
                        postings[term][0].append(len(self._paragraphs))
                        postings[term][1].append(count)
                    self._paragraphs.append(_Paragraph(page, text))
                    page_ids.append(page_id)
                    lengths.append(len(title) + len(words))
        total = len(self._paragraphs)
        self._postings = {
            term: (np.array(positions, dtype=np.int64), np.array(counts, dtype=np.float64))
            for term, (positions, counts) in postings.items()
        }
        self._idf = {
            term: math.log(1 + (total - len(ids) + 0.5) / (len(ids) + 0.5)) for term, (ids, _) in postings.items()
        }
        self._page_ids = np.array(page_ids, dtype=np.int64)
        mean_length = sum(lengths) / max(total, 1)
        self._norms = _BM25_K1 * (1 - _BM25_B + _BM25_B * np.array(lengths, dtype=np.float64) / mean_length)

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        """The best-matching pages as ``{"title", "url", "snippet"}``, like a live backend's raw results; ties go to
        the page whose first matching paragraph comes first, and within a page to its first best paragraph."""
        scores = np.zeros(len(self._paragraphs))
        for term in dict.fromkeys(_tokens(query)):
            if (posting := self._postings.get(term)) is not None:
                positions, counts = posting
                scores[positions] += self._idf[term] * counts * (_BM25_K1 + 1) / (counts + self._norms[positions])
        hits = np.flatnonzero(scores)
        if not hits.size:
            return []
        pages = self._page_ids[hits]
        order = np.lexsort((hits, -scores[hits], pages))
        starts = np.flatnonzero(np.r_[True, pages[order][1:] != pages[order][:-1]])
        best, first_seen = hits[order[starts]], np.minimum.reduceat(hits[order], starts)
        ranked = best[np.lexsort((first_seen, -scores[best]))][:max_results]
        return [
            {"title": paragraph.page.title, "url": paragraph.page.url, "snippet": paragraph.text[:SNIPPET_CHARS]}
            for paragraph in (self._paragraphs[position] for position in ranked)
        ]

    def page(self, url: str) -> WebPage:
        """Raises ``LookupError`` for a URL the snapshot does not hold, which the protocol prices as a failed call."""
        if (page := self._pages.get(url_key(url))) is None:
            raise LookupError(f"{url} is not in the web snapshot: read a URL that web_search returned")
        return page


@functools.cache
def load_web_snapshot(pages_file: str) -> WebSnapshot:
    """The pages in ``pages_file`` (JSON lines of url, title, markdown), read once per process; raises
    ``FileNotFoundError`` for a missing file."""
    path = Path(pages_file)
    if not path.is_file():
        raise FileNotFoundError(f"no web snapshot at {path}: build_web_qa_dataset.py writes pages.jsonl")
    return WebSnapshot(load_pages(path))
