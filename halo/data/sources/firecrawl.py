"""Firecrawl v2 client: search, scrape and crawl the web into main-content markdown pages, waiting out rate limits and
tallying the credits each reply reports."""

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from halo.env import env_str

logger = logging.getLogger(__name__)

FIRECRAWL_BASE_URL = "https://api.firecrawl.dev/v2"
FIRECRAWL_API_KEY_VARIABLE = "FIRECRAWL_API_KEY"
_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503})
_MAX_ATTEMPTS = 5
_REQUEST_TIMEOUT_SECONDS = 120.0
_CRAWL_POLL_SECONDS = 2.0
_SCRAPE_OPTIONS = {"formats": ["markdown"], "onlyMainContent": True}


class FirecrawlError(RuntimeError):
    pass


@dataclass(frozen=True)
class WebPage:
    url: str
    title: str
    markdown: str


def _page(item: dict[str, Any]) -> WebPage | None:
    """``None`` for a result Firecrawl returned without a body (a failed or skipped scrape)."""
    markdown = (item.get("markdown") or "").strip()
    if not markdown:
        return None
    metadata = item.get("metadata") or {}
    url = metadata.get("sourceURL") or metadata.get("url") or item.get("url") or ""
    return WebPage(url=url, title=metadata.get("title") or item.get("title") or url, markdown=markdown)


def _pages(items: list[dict[str, Any]]) -> list[WebPage]:
    return [page for page in map(_page, items) if page is not None]


class FirecrawlClient:
    def __init__(self, api_key: str | None = None, *, http: httpx.Client | None = None):
        key = api_key or env_str(FIRECRAWL_API_KEY_VARIABLE)
        if not key:
            raise FirecrawlError(f"no Firecrawl key: set {FIRECRAWL_API_KEY_VARIABLE} (firecrawl.dev/app/api-keys)")
        self._http = http or httpx.Client(timeout=_REQUEST_TIMEOUT_SECONDS)
        self._headers = {"Authorization": f"Bearer {key}"}
        self.credits_used = 0

    def search(self, query: str, *, limit: int, tbs: str | None = None) -> list[WebPage]:
        """``tbs`` is Google's time filter (``qdr:m`` is the past month)."""
        body: dict[str, Any] = {"query": query, "limit": limit, "scrapeOptions": _SCRAPE_OPTIONS}
        if tbs:
            body["tbs"] = tbs
        reply = self._call("POST", f"{FIRECRAWL_BASE_URL}/search", body)
        self.credits_used += int(reply.get("creditsUsed") or 0)
        return _pages(reply.get("data", {}).get("web", []))

    def scrape(self, url: str) -> WebPage | None:
        reply = self._call("POST", f"{FIRECRAWL_BASE_URL}/scrape", {"url": url, **_SCRAPE_OPTIONS})
        self.credits_used += int(reply.get("creditsUsed") or 1)
        return _page(reply.get("data") or {})

    def crawl(self, url: str, *, limit: int, include_paths: list[str] | None = None) -> list[WebPage]:
        """Starts a crawl, polls it to a terminal state and follows every ``next`` page of its results."""
        body: dict[str, Any] = {"url": url, "limit": limit, "scrapeOptions": _SCRAPE_OPTIONS}
        if include_paths:
            body["includePaths"] = include_paths
        job = self._call("POST", f"{FIRECRAWL_BASE_URL}/crawl", body)["id"]
        status_url = f"{FIRECRAWL_BASE_URL}/crawl/{job}"
        status = self._call("GET", status_url)
        while status.get("status") == "scraping":
            time.sleep(_CRAWL_POLL_SECONDS)
            status = self._call("GET", status_url)
        if status.get("status") != "completed":
            raise FirecrawlError(f"crawl {job} failed: {status.get('error') or status.get('status')}")
        self.credits_used += int(status.get("creditsUsed") or 0)
        items = list(status.get("data", []))
        while status.get("next"):
            status = self._call("GET", status["next"])
            items.extend(status.get("data", []))
        return _pages(items)

    def _call(self, method: str, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        for attempt in range(_MAX_ATTEMPTS):
            response = self._http.request(method, url, json=body, headers=self._headers)
            if response.status_code < 400:
                return response.json()
            if response.status_code == 402:
                raise FirecrawlError("Firecrawl answered 402: the account is out of credits")
            if response.status_code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS - 1:
                raise FirecrawlError(
                    f"Firecrawl {method} {url} answered {response.status_code}: {response.text[:300]}"
                )
            wait = float(response.headers.get("Retry-After") or 2.0**attempt)
            logger.warning("Firecrawl answered %d; retrying in %.0f s", response.status_code, wait)
            time.sleep(wait)
        raise AssertionError("unreachable")
