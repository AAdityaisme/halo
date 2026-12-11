"""Hard research items from release-note series in a page pack: a fact about one release, which a search on the
question can land on a sibling release for; a fact the question reaches only through a value a second page states;
and a question about a release the frozen web withholds or never held (gold ``not stated``). A YAML spec names each
series' URLs and the patterns that quote its facts. The same pack, spec, split and seed give the same items and web."""

import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import Passage, build_qa_row
from halo.rewards.graders.matching import rewrite_dates

NOT_STATED = "not stated"
SPLITS = ("train", "heldout", "fresh")
VALUE_TYPES = ("date", "version", "minor")

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_VERSION_VALUE = re.compile(r"\d+(?:\.\d+){2,}")
_MINOR_VALUE = re.compile(r"\d+\.\d+")
_PARAGRAPH = re.compile(r"\n\s*\n")
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)[a-z]*\.?"
_ANY_VALUE = {
    "date": rf"\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH},?\s+\d{{4}}",
    "version": r"\d+\.\d+\.\d+",
    "minor": r"\d+\.\d+",
}


@dataclass(frozen=True)
class FactRule:
    """``pattern`` may hold ``{version}`` and has a ``value`` group; its whole match is the gold span."""

    kind: str
    pattern: str
    value_type: str


@dataclass(frozen=True)
class Series:
    """``url`` selects the series' pages and its ``version`` group names the release (``-`` and ``_`` read as ``.``),
    unless ``title_version`` finds it in the page title."""

    name: str
    product: str
    split: str
    url: re.Pattern[str]
    title_version: re.Pattern[str] | None
    facts: tuple[FactRule, ...]


@dataclass(frozen=True)
class Bridge:
    """A ``source`` release's ``fact`` names a ``target`` release: ``target_version`` finds its version in the value,
    ``target_format`` completes it. The question asks the target's ``target_fact`` through the source release alone."""

    source: str
    fact: str
    target: str
    target_fact: str
    target_version: re.Pattern[str]
    target_format: str
    questions: tuple[str, ...]


@dataclass(frozen=True)
class HardSpec:
    series: dict[str, Series]
    bridges: tuple[Bridge, ...]
    questions: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class Fact:
    value: str
    evidence: str


@dataclass(frozen=True)
class Release:
    series: str
    version: str
    page: WebPage
    facts: dict[str, Fact]


def load_hard_spec(path: Path) -> HardSpec:
    """The spec at ``path`` (JSON or YAML): ``questions`` maps a fact kind to templates over ``{product}`` and
    ``{version}``; each ``series`` names its ``product``, ``split``, ``url`` pattern (a ``version`` group, or
    ``title_version`` on the title) and ``facts`` (``pattern`` with a ``value`` group, ``value_type``); each bridge
    asks for a ``target`` series' fact through a ``source`` fact. Raises ``ValueError`` on an unknown split or value
    type, a ``minor`` fact with questions (the grader reads ``3.12`` as near ``3.13``, so a minor version only bridges),
    or a bridge across splits or through a fact its series does not quote."""
    raw = yaml.safe_load(path.read_text())
    series: dict[str, Series] = {}
    for name, entry in raw["series"].items():
        facts = tuple(FactRule(kind, **rule) for kind, rule in (entry.get("facts") or {}).items())
        if entry["split"] not in SPLITS or any(rule.value_type not in VALUE_TYPES for rule in facts):
            raise ValueError(f"series {name}: split must be one of {SPLITS}, value_type one of {VALUE_TYPES}")
        title_version = entry.get("title_version")
        series[name] = Series(
            name,
            entry["product"],
            entry["split"],
            re.compile(entry["url"]),
            re.compile(title_version) if title_version else None,
            facts,
        )
    questions = {kind: tuple(templates) for kind, templates in raw["questions"].items()}
    minor = {rule.kind for entry in series.values() for rule in entry.facts if rule.value_type == "minor"}
    if minor & questions.keys():
        raise ValueError(
            f"minor-version facts {sorted(minor & questions.keys())} take no questions; use them in bridges"
        )
    bridges = tuple(
        Bridge(
            source=entry["source"],
            fact=entry["fact"],
            target=entry["target"],
            target_fact=entry["target_fact"],
            target_version=re.compile(entry.get("target_version", r"(?P<version>.+)")),
            target_format=entry.get("target_format", "{version}"),
            questions=tuple(entry["questions"]),
        )
        for entry in raw.get("bridges") or ()
    )
    for bridge in bridges:
        if series[bridge.source].split != series[bridge.target].split:
            raise ValueError(f"bridge {bridge.source}>{bridge.target} crosses splits; keep each bridge in one split")
        kinds = {(bridge.source, bridge.fact), (bridge.target, bridge.target_fact)}
        if not all(kind in {rule.kind for rule in series[name].facts} for name, kind in kinds):
            raise ValueError(f"bridge {bridge.source}>{bridge.target} names a fact its series does not quote")
    return HardSpec(series, bridges, questions)


def iso_date(text: str) -> str:
    """``text``, one date in ISO or written form (``Oct. 7, 2024``, ``June 24th, 2025``, ``24 Jun 2025``), as
    ``YYYY-MM-DD``; raises ``ValueError`` on anything else."""
    iso = rewrite_dates(" ".join(text.split()))
    if not _ISO_DATE.fullmatch(iso):
        raise ValueError(f"unparsed date {text!r}")
    return datetime.fromisoformat(iso).date().isoformat()


def _value(raw: str, value_type: str) -> str | None:
    """The canonical answer, or ``None``: the web-research grader reads a two-part version (``3.12``) as a number within
    tolerance of its neighbors, so a ``version`` keeps three or more parts and a ``minor`` only ever names a release."""
    raw = " ".join(raw.split())
    if value_type != "date":
        raw = raw.replace("_", ".")
        return raw if (_VERSION_VALUE if value_type == "version" else _MINOR_VALUE).fullmatch(raw) else None
    try:
        return iso_date(raw)
    except ValueError:
        return None


def series_version(series: Series, page: WebPage) -> str | None:
    match = series.url.search(page.url)
    if not match:
        return None
    if series.title_version:
        found = series.title_version.search(page.title)
        return found["version"] if found else None
    return re.sub(r"[-_]", ".", match["version"])


def find_releases(pages: list[WebPage], spec: HardSpec, window: int) -> list[Release]:
    """Every page a series' URL pattern selects, with the facts its rules quote within its first ``window``
    characters (what one default ``read_page`` shows), each kept only when every match of its pattern gives one value. A
    version two pages claim keeps the first URL in sorted order."""
    releases: dict[tuple[str, str], Release] = {}
    for page in sorted(pages, key=lambda page: page.url):
        for series in spec.series.values():
            version = series_version(series, page)
            if not version or (series.name, version) in releases:
                continue
            text, facts = page.markdown[:window], {}
            for rule in series.facts:
                found = list(re.finditer(rule.pattern.replace("{version}", re.escape(version)), text))
                values = {_value(match["value"], rule.value_type) for match in found}
                if len(values) == 1 and None not in values:
                    facts[rule.kind] = Fact(values.pop(), found[0].group(0))
            releases[(series.name, version)] = Release(series.name, version, page, facts)
    return list(releases.values())


def _value_pattern(value: str | None, value_type: str) -> re.Pattern[str]:
    """``value`` as another page may write it (a date in ISO, ``Aug. 28, 2025``, ``28 August 2025`` or a URL slug's
    ``2025/8/28`` form), or any value of ``value_type`` for ``None``."""
    if value is None:
        return re.compile(rf"(?<![\w.])(?:{_ANY_VALUE[value_type]})(?![\w]|\.\d)", re.IGNORECASE)
    if value_type != "date":
        return re.compile(rf"(?<![\w.]){re.escape(value)}(?![\w]|\.\d)")
    day = datetime.fromisoformat(value).date()
    month, dom = day.strftime("%B")[:3] + r"[a-z]*\.?", rf"0?{day.day}(?:st|nd|rd|th)?"
    slug = rf"{day.year}/0?{day.month}/0?{day.day}"
    forms = (re.escape(value), slug, rf"{month}\s+{dom},?\s+{day.year}", rf"{dom}\s+{month},?\s+{day.year}")
    return re.compile("|".join(rf"(?<![\w-])(?:{form})(?![\w-])" for form in forms), re.IGNORECASE)


def _stated_elsewhere(paragraphs: list[tuple[str, str]], skip: set[str], version: str, value: re.Pattern[str]) -> bool:
    """Whether a paragraph of a page outside ``skip`` names ``version`` (bare or ``v``-prefixed, any product) beside
    ``value``, and so may state the fact."""
    token = re.compile(rf"(?<![\w.])v?{re.escape(version)}(?![\w]|\.\d)")
    return any(
        url not in skip and version in text and token.search(text) and value.search(text) for url, text in paragraphs
    )


def _item(question: str, answer: str, page: WebPage, evidence: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {**build_qa_row(Passage(url=page.url, title=page.title, text=evidence), question, answer, evidence), **meta}


def build_hard_items(
    releases: list[Release], pages: list[WebPage], spec: HardSpec, split: str, seed: int, withheld_share: float
) -> tuple[list[dict[str, Any]], list[WebPage], Counter]:
    """Candidate items of ``split``, its frozen web and the facts skipped by reason: ``pages`` minus a seeded ``withheld_share`` of the split's
    release pages. A fact of a kept release becomes a ``single_hop`` item and a bridge through a kept source a
    ``multi_hop`` one; a fact of a withheld release, or a bridge whose target page the web lacks, becomes an ``absent``
    item (gold ``not stated``). An answerable item is dropped when a paragraph of another page names its release
    beside its value, so one page states each fact; an absent one when a paragraph names its release beside any
    value of the fact's type, so no page could hold the answer. ``hop_queries`` are the searches, one per release,
    that an agent knowing the chain would run, and ``hops`` the pages the first of them must find."""
    rng = random.Random(f"{split}:{seed}")
    held = {(r.series, r.version): r for r in releases if r.page.url in {page.url for page in pages}}
    mine = sorted(
        (r for r in held.values() if spec.series[r.series].split == split), key=lambda r: (r.series, r.version)
    )
    withheld = {release.page.url for release in mine if rng.random() < withheld_share}
    web = [page for page in pages if page.url not in withheld]
    paragraphs = [(page.url, text) for page in web for text in _PARAGRAPH.split(page.markdown)]
    value_types = {(name, rule.kind): rule.value_type for name, series in spec.series.items() for rule in series.facts}
    items: list[dict[str, Any]] = []
    skipped: Counter = Counter()

    def query(release: Release) -> str:
        return f"{spec.series[release.series].product} {release.version}"

    for release in mine:
        product = spec.series[release.series].product
        for kind, fact in release.facts.items():
            if kind not in spec.questions:
                continue
            meta = {"family": "single_hop", "kind": kind, "series": release.series, "version": release.version}
            absent = release.page.url in withheld
            value = _value_pattern(None if absent else fact.value, value_types[(release.series, kind)])
            if _stated_elsewhere(paragraphs, {release.page.url}, release.version, value):
                skipped[f"stated_elsewhere:{release.series}"] += 1
                continue
            question = rng.choice(spec.questions[kind]).format(product=product, version=release.version)
            if absent:
                meta |= {"family": "absent", "hops": [], "hop_queries": [query(release)]}
                items.append(_item(question, NOT_STATED, release.page, "", meta))
            else:
                meta |= {"hops": [release.page.url], "hop_queries": [query(release)]}
                items.append(_item(question, fact.value, release.page, fact.evidence, meta))

    for bridge in spec.bridges:
        for release in mine:
            fact = release.facts.get(bridge.fact)
            found = fact and bridge.target_version.search(fact.value)
            if release.series != bridge.source or release.page.url in withheld or not found:
                continue
            target_version = bridge.target_format.format(version=found["version"])
            target = held.get((bridge.target, target_version))
            meta = {
                "family": "multi_hop",
                "kind": f"{bridge.fact}>{bridge.target_fact}",
                "series": release.series,
                "version": release.version,
                "bridge_value": fact.value,
                "target_version": target_version,
            }
            reachable = target is not None and target.page.url not in withheld
            end = target.facts.get(bridge.target_fact) if reachable else None
            if reachable and not end:
                skipped[f"target_lacks_fact:{release.series}>{bridge.target}"] += 1
                continue
            value = _value_pattern(end.value if end else None, value_types[(bridge.target, bridge.target_fact)])
            skip = {release.page.url} | ({target.page.url} if target else set())
            if _stated_elsewhere(paragraphs, skip, target_version, value):
                skipped[f"stated_elsewhere:{release.series}>{bridge.target}"] += 1
                continue
            question = rng.choice(bridge.questions).format(version=release.version)
            if end:
                meta |= {"hops": [release.page.url, target.page.url], "hop_queries": [query(release), query(target)]}
                items.append(_item(question, end.value, target.page, end.evidence, meta))
                continue
            target_query = f"{spec.series[bridge.target].product} {target_version}"
            meta |= {"family": "absent", "hops": [release.page.url], "hop_queries": [query(release), target_query]}
            items.append(_item(question, NOT_STATED, release.page, "", meta))
    return items, web, skipped
