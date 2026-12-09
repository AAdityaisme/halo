#!/usr/bin/env python
"""The Firecrawl v2 client against recorded-shape replies: search, scrape and a paged crawl each return clean
markdown pages, a rate limit is waited out, an exhausted account fails loud and credits are tallied."""

import json

import httpx
import pytest

from halo.data.sources import firecrawl
from halo.data.sources.firecrawl import FirecrawlClient, FirecrawlError, WebPage

_PARIS = {
    "markdown": "# Paris\n\nParis is the capital of France.",
    "metadata": {"title": "Paris - Wikipedia", "sourceURL": "https://en.wikipedia.org/wiki/Paris", "statusCode": 200},
}
_LYON = {
    "markdown": "# Lyon\n\nLyon is the third-largest city of France.",
    "metadata": {"title": "Lyon", "sourceURL": "https://en.wikipedia.org/wiki/Lyon", "statusCode": 200},
}


def _client(handler, sent: list[httpx.Request]) -> FirecrawlClient:
    def recording(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return handler(request)

    return FirecrawlClient("fc-test", http=httpx.Client(transport=httpx.MockTransport(recording)))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(firecrawl.time, "sleep", waits.append)
    return waits


def test_search_posts_the_query_and_returns_each_scraped_result_as_a_page():
    sent: list[httpx.Request] = []
    web = [
        {"url": "https://en.wikipedia.org/wiki/Paris", "title": "Paris", "description": "Capital.", **_PARIS},
        {"url": "https://example.com/empty", "title": "Empty", "description": "No body.", "markdown": None},
    ]
    client = _client(
        lambda r: httpx.Response(200, json={"success": True, "data": {"web": web}, "creditsUsed": 3}), sent
    )

    pages = client.search("capital of France", limit=2)

    assert pages == [WebPage("https://en.wikipedia.org/wiki/Paris", "Paris - Wikipedia", _PARIS["markdown"])]
    assert (sent[0].method, str(sent[0].url)) == ("POST", "https://api.firecrawl.dev/v2/search")
    assert sent[0].headers["Authorization"] == "Bearer fc-test"
    body = json.loads(sent[0].content)
    assert body["query"] == "capital of France" and body["limit"] == 2
    assert body["scrapeOptions"]["formats"] == ["markdown"] and body["scrapeOptions"]["onlyMainContent"] is True
    assert client.credits_used == 3


def test_scrape_returns_the_page_at_its_source_url():
    sent: list[httpx.Request] = []
    client = _client(lambda r: httpx.Response(200, json={"success": True, "data": _PARIS}), sent)

    page = client.scrape("https://en.wikipedia.org/wiki/Paris")

    assert page == WebPage("https://en.wikipedia.org/wiki/Paris", "Paris - Wikipedia", _PARIS["markdown"])
    assert json.loads(sent[0].content)["url"] == "https://en.wikipedia.org/wiki/Paris"


def test_crawl_polls_until_done_and_follows_every_next_page():
    sent: list[httpx.Request] = []
    replies = iter(
        [
            httpx.Response(
                200, json={"success": True, "id": "job-1", "url": "https://api.firecrawl.dev/v2/crawl/job-1"}
            ),
            httpx.Response(200, json={"status": "scraping", "total": 2, "completed": 0, "data": []}),
            httpx.Response(
                200,
                json={
                    "status": "completed",
                    "total": 2,
                    "completed": 2,
                    "creditsUsed": 2,
                    "data": [_PARIS],
                    "next": "https://api.firecrawl.dev/v2/crawl/job-1?skip=1",
                },
            ),
            httpx.Response(
                200, json={"status": "completed", "total": 2, "completed": 2, "creditsUsed": 2, "data": [_LYON]}
            ),
        ]
    )
    client = _client(lambda r: next(replies), sent)

    pages = client.crawl("https://en.wikipedia.org/wiki/France", limit=2, include_paths=["/wiki/.*"])

    assert [page.title for page in pages] == ["Paris - Wikipedia", "Lyon"]
    start = json.loads(sent[0].content)
    assert start["limit"] == 2 and start["includePaths"] == ["/wiki/.*"]
    assert [str(r.url) for r in sent[1:]] == [
        "https://api.firecrawl.dev/v2/crawl/job-1",
        "https://api.firecrawl.dev/v2/crawl/job-1",
        "https://api.firecrawl.dev/v2/crawl/job-1?skip=1",
    ]
    assert client.credits_used == 2


def test_a_failed_crawl_raises():
    replies = iter(
        [
            httpx.Response(200, json={"success": True, "id": "job-2"}),
            httpx.Response(200, json={"status": "failed", "total": 0, "completed": 0, "data": []}),
        ]
    )
    with pytest.raises(FirecrawlError, match="crawl job-2 failed"):
        _client(lambda r: next(replies), []).crawl("https://example.com", limit=5)


def test_a_rate_limit_is_waited_out_for_its_retry_after(no_sleep):
    replies = iter(
        [
            httpx.Response(429, headers={"Retry-After": "7"}, json={"error": "Too many requests"}),
            httpx.Response(502, json={"error": "bad gateway"}),
            httpx.Response(200, json={"success": True, "data": _PARIS}),
        ]
    )
    page = _client(lambda r: next(replies), []).scrape("https://en.wikipedia.org/wiki/Paris")

    assert page.title == "Paris - Wikipedia"
    assert no_sleep == [7.0, 2.0]


def test_an_exhausted_account_fails_loud_without_retrying():
    sent: list[httpx.Request] = []
    client = _client(lambda r: httpx.Response(402, json={"error": "Payment required"}), sent)

    with pytest.raises(FirecrawlError, match="402.*credits"):
        client.scrape("https://example.com")
    assert len(sent) == 1


def test_a_missing_key_is_refused(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    with pytest.raises(FirecrawlError, match="FIRECRAWL_API_KEY"):
        FirecrawlClient()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
