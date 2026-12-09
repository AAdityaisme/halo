"""A frozen web: a pages file ``build_web_qa_dataset.py`` saved (``pages.jsonl``, ``train_pages.jsonl``), searched
with BM25 over paragraphs and read by URL. Rollouts and evals on it make no API call and see the same web on every
rerun."""

import functools
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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
    terms: Counter[str]
    length: int


class WebSnapshot:
    """BM25 over every paragraph, each indexed with its page's title; a page ranks by its best paragraph, which is
    also its snippet."""

    def __init__(self, pages: list[WebPage]):
        self._pages = {url_key(page.url): page for page in pages}
        self._paragraphs: list[_Paragraph] = []
        for page in self._pages.values():
            title = _tokens(page.title)
            for text in (part.strip() for part in page.markdown.split("\n\n")):
                if words := _tokens(text):
                    self._paragraphs.append(_Paragraph(page, text, Counter(title + words), len(title) + len(words)))
        frequency = Counter(term for paragraph in self._paragraphs for term in paragraph.terms)
        count = len(self._paragraphs)
        self._idf = {term: math.log(1 + (count - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}
        self._mean_length = sum(paragraph.length for paragraph in self._paragraphs) / max(count, 1)

    def _score(self, paragraph: _Paragraph, query: list[str]) -> float:
        norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * paragraph.length / self._mean_length)
        return sum(
            self._idf[term] * tf * (_BM25_K1 + 1) / (tf + norm)
            for term in query
            if (tf := paragraph.terms.get(term, 0))
        )

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        """The best-matching pages as ``{"title", "url", "snippet"}``, like a live backend's raw results."""
        terms = list(dict.fromkeys(_tokens(query)))
        best: dict[str, tuple[float, _Paragraph]] = {}
        for paragraph in self._paragraphs:
            score = self._score(paragraph, terms)
            key = url_key(paragraph.page.url)
            if score > 0 and score > best.get(key, (0.0, None))[0]:
                best[key] = (score, paragraph)
        ranked = sorted(best.values(), key=lambda hit: -hit[0])[:max_results]
        return [
            {"title": paragraph.page.title, "url": paragraph.page.url, "snippet": paragraph.text[:SNIPPET_CHARS]}
            for _score, paragraph in ranked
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
