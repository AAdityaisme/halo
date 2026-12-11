"""Credential-free eval items from a page pack: a sentence one page states, and no other pack or excluded page does,
becomes a question asking for the date or number blanked out of it, the sentence its gold span. The same pack and seed
give the same items and frozen web. A share of pages can be withheld from that web, their items' gold ``not stated``."""

import random
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import Passage, build_qa_row
from halo.data.web_qa_overlap import NGRAM, PageIndex
from halo.rewards.graders.matching import fold_span

NOT_STATED = "not stated"
MAX_SENTENCE_WORDS = 45
ITEMS_PER_PAGE = 3

_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = re.compile(rf"\b(?:(?:{_MONTHS}) \d{{1,2}}, \d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})\b")
_NUMBER = re.compile(r"(?<![\w.,#/@-])v?\d+(?:[.,]\d+)*(?![\w-]|[.,]\d)")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_EMPHASIS = re.compile(r"(?<!\\)[*_`]")
_ESCAPE = re.compile(r"\\(.)")
_LEAD = re.compile(r"^\s*(?:#+|[-*+>]|\d+[.)])\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_BLANK = "____"


def _plain(sentence: str) -> str:
    return " ".join(_ESCAPE.sub(r"\1", _EMPHASIS.sub("", _LINK.sub(r"\1", sentence))).split())


def _sentences(markdown: str) -> list[str]:
    """Prose sentences of a page, as the page writes them: capitalized, ended by ``.``, ``!`` or ``?``, with no table
    row, heading or bare URL."""
    found = []
    for line in markdown.splitlines():
        if "|" in line or line.lstrip().startswith("#"):
            continue
        for sentence in _SENTENCE_END.split(_LEAD.sub("", line).strip()):
            plain = _plain(sentence)
            if (
                NGRAM <= len(plain.split()) <= MAX_SENTENCE_WORDS
                and plain[0].isupper()
                and plain[-1] in ".!?"
                and "http" not in plain
            ):
                found.append(sentence)
    return found


def _facts(plain: str) -> list[tuple[str, str]]:
    """The dates and numbers a sentence states once, each with its noun, numbers inside a date left out."""
    dates = [match.group(0) for match in _DATE.finditer(plain)]
    rest = _DATE.sub(" ", plain)
    numbers = [match.group(0) for match in _NUMBER.finditer(rest) if len(match.group(0)) >= 2]
    found = [(value, "date") for value in dates] + [(value, "number") for value in numbers]
    return [(value, noun) for value, noun in found if plain.count(value) == 1]


def _question(page: WebPage, plain: str, value: str, noun: str) -> str:
    host = urlsplit(page.url).netloc.removeprefix("www.")
    return f'On the page "{page.title}" ({host}), which {noun} fills the blank: "{plain.replace(value, _BLANK)}"?'


def build_cloze_items(
    pack: Iterable[WebPage],
    *,
    seed: int,
    count: int,
    exclude_pages: Iterable[WebPage] = (),
    exclude_items: Iterable[dict[str, Any]] = (),
    absent_share: float = 0.0,
) -> tuple[list[dict[str, Any]], list[WebPage]]:
    """Up to ``count`` rows (``question``, ``answer``, ``evidence``, ``source_url`` …) and the frozen web to answer them
    on: the pack less its withheld pages. A sentence that a second pack page, an ``exclude_pages`` page or an
    ``exclude_items`` gold span states is never drawn, at most :data:`ITEMS_PER_PAGE` items come from one page."""
    pack = sorted(pack, key=lambda page: page.url)
    rng = random.Random(seed)
    withheld = {page.url for page in pack if rng.random() < absent_share}
    pack_index, excluded = PageIndex(pack), PageIndex(exclude_pages)
    used = {fold_span(str(row.get("evidence") or "")) for row in exclude_items}
    candidates = [(page, sentence) for page in pack for sentence in _sentences(page.markdown)]
    rng.shuffle(candidates)
    rows: list[dict[str, Any]] = []
    per_page: dict[str, int] = {}
    for page, sentence in candidates:
        if len(rows) == count:
            break
        plain = _plain(sentence)
        facts = _facts(plain)
        if not facts or per_page.get(page.url, 0) == ITEMS_PER_PAGE or fold_span(sentence) in used:
            continue
        if len(pack_index.holders(sentence)) > 1 or excluded.holders(sentence):
            continue
        value, noun = rng.choice(facts)
        used.add(fold_span(sentence))
        per_page[page.url] = per_page.get(page.url, 0) + 1
        absent = page.url in withheld
        rows.append(
            build_qa_row(
                Passage(url=page.url, title=page.title, text=sentence),
                _question(page, plain, value, noun),
                NOT_STATED if absent else value,
                "" if absent else sentence,
            )
        )
    return rows, [page for page in pack if page.url not in withheld]
