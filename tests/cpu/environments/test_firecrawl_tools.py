#!/usr/bin/env python
"""Firecrawl in the environments: the ``firecrawl`` search backend on both transports and its auto-select rank, and
the ``read_page`` tool that ``qa_search`` registers under ``include_page_reader``."""

import json

import httpx
import pytest

from halo.data.sources import firecrawl
from halo.environments.registry import build_environment
from halo.environments.tools import web_pages
from halo.environments.tools import web_search as ws
from halo.environments.tools.toolsets import build_page_tools
from halo.environments.tools.web_search import async_web_search, web_search_raw

_WEB = [
    {
        "url": "https://en.wikipedia.org/wiki/Paris",
        "title": "Paris",
        "description": "Paris is the\ncapital of France.",
    },
    {"url": "https://www.britannica.com/place/Paris", "title": "Paris | Britannica", "description": "City."},
]
_BODY = "# Paris\n\nParis is the capital of France. " + "x" * 30_000


@pytest.fixture
def firecrawl_http(monkeypatch):
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path == "/v2/search":
            return httpx.Response(200, json={"success": True, "data": {"web": _WEB}, "creditsUsed": 2})
        metadata = {"title": "Paris - Wikipedia", "sourceURL": "https://en.wikipedia.org/wiki/Paris"}
        return httpx.Response(200, json={"success": True, "data": {"markdown": _BODY, "metadata": metadata}})

    transport = httpx.MockTransport(handler)
    sync_client, async_client = httpx.Client, httpx.AsyncClient

    def request(method, url, **kwargs):
        with sync_client(transport=transport) as client:
            return client.request(method, url, **kwargs)

    monkeypatch.setattr(ws.httpx, "request", request)
    monkeypatch.setattr(ws.httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    monkeypatch.setattr(firecrawl.httpx, "Client", lambda **kwargs: sync_client(transport=transport, **kwargs))
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    web_pages._scrape.cache_clear()
    return sent


async def test_firecrawl_search_posts_the_query_with_its_key_on_both_transports(firecrawl_http):
    [first, _] = web_search_raw("capital of France", max_results=2, backend="firecrawl")
    await async_web_search("capital of France", max_results=2, backend="firecrawl")

    assert first == {
        "title": "Paris",
        "url": "https://en.wikipedia.org/wiki/Paris",
        "snippet": "Paris is the capital of France.",
    }
    assert len(firecrawl_http) == 2
    for request in firecrawl_http:
        assert (request.method, str(request.url)) == ("POST", "https://api.firecrawl.dev/v2/search")
        assert json.loads(request.content) == {"query": "capital of France", "limit": 2}
        assert request.headers["Authorization"] == "Bearer fc-test"


def test_firecrawl_is_auto_selected_by_its_key_after_the_other_keyed_backends(monkeypatch):
    for var in ("SERPER_API_KEY", "BRAVE_API_KEY", "TAVILY_API_KEY", "KEENABLE_API_KEY", "FIRECRAWL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    assert ws._resolve_backend(None)[0] == "firecrawl"
    monkeypatch.setenv("KEENABLE_API_KEY", "kn-test")
    assert ws._resolve_backend(None)[0] == "keenable"


async def test_read_page_returns_the_title_url_and_markdown_cut_to_its_budget(firecrawl_http):
    tool = build_page_tools().get("read_page")

    text = await tool.async_handler(url="https://en.wikipedia.org/wiki/Paris", max_chars=100)

    assert text.startswith("# Paris - Wikipedia\nURL: https://en.wikipedia.org/wiki/Paris\n\n# Paris\n\nParis is")
    assert text.endswith(f"[page cut at 100 of {len(_BODY)} characters]")
    assert json.loads(firecrawl_http[0].content)["url"] == "https://en.wikipedia.org/wiki/Paris"


def test_a_page_read_again_in_the_process_costs_no_second_scrape(firecrawl_http):
    tool = build_page_tools().get("read_page")
    url = "https://en.wikipedia.org/wiki/Paris_cached"

    first = tool.handler(url=url, max_chars=50)
    second = tool.handler(url=url, max_chars=200)

    assert len(firecrawl_http) == 1 and len(second) > len(first)


def test_read_page_caps_the_budget_a_model_asks_for(firecrawl_http):
    text = build_page_tools().get("read_page").handler(url="https://en.wikipedia.org/wiki/Paris", max_chars=10**9)
    assert f"cut at {web_pages.MAX_PAGE_CHARS} of" in text


def test_a_read_without_a_key_names_the_variable(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    web_pages._scrape.cache_clear()
    tool = build_environment("qa_search", {"search_backend": "duckduckgo", "include_page_reader": True}).registry.get(
        "read_page"
    )
    with pytest.raises(firecrawl.FirecrawlError, match="FIRECRAWL_API_KEY"):
        tool.handler(url="https://example.com")


def test_qa_search_registers_read_page_only_when_asked(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    assert "read_page" not in build_environment("qa_search", {"search_backend": "firecrawl"}).registry.names()
    env = build_environment("qa_search", {"search_backend": "firecrawl", "include_page_reader": True})
    assert {"web_search", "read_page"} <= set(env.registry.names())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
