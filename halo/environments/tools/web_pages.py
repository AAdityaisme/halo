"""The ``read_page`` tool's body: one URL through Firecrawl's scrape, returned as main-content markdown cut to a
character budget the model picks up to :data:`MAX_PAGE_CHARS`. Pages are cached per process, since a group's rollouts
read the same pages and every scrape costs a credit against a per-minute limit."""

import asyncio
import functools

import httpx

from halo.data.sources.firecrawl import FirecrawlClient, WebPage

DEFAULT_PAGE_CHARS = 6000
MAX_PAGE_CHARS = 20_000
_SCRAPE_TIMEOUT_SECONDS = 60.0
PAGE_CACHE_SIZE = 1024


@functools.lru_cache(maxsize=PAGE_CACHE_SIZE)
def _scrape(url: str) -> WebPage | None:
    with httpx.Client(timeout=_SCRAPE_TIMEOUT_SECONDS) as http:
        return FirecrawlClient(http=http).scrape(url)


def render_page(page: WebPage, max_chars: int) -> str:
    """The page's title, URL and markdown cut to ``max_chars``, clamped to ``[1, MAX_PAGE_CHARS]``."""
    budget = max(1, min(int(max_chars), MAX_PAGE_CHARS))
    text = page.markdown[:budget]
    if len(page.markdown) > budget:
        text += f"\n\n[page cut at {budget} of {len(page.markdown)} characters]"
    return f"# {page.title}\nURL: {page.url}\n\n{text}"


def read_page(url: str, max_chars: int = DEFAULT_PAGE_CHARS) -> str:
    """Raises on a Firecrawl fault or a missing key, which the protocol prices as a failed call and the cache does not
    keep."""
    page = _scrape(url)
    if page is None:
        return f"{url}: the page has no readable text."
    return render_page(page, max_chars)


async def async_read_page(url: str, max_chars: int = DEFAULT_PAGE_CHARS) -> str:
    return await asyncio.to_thread(read_page, url, max_chars)
