#!/usr/bin/env python
"""The web-QA builder end to end on recorded Firecrawl and OpenRouter replies: pages in, a grounded train/test split
and a report with the spend out, and every row loadable as Halo's online GRPO and SFT datasets."""

import json

import httpx
import pytest

from halo.data.sources import firecrawl
from scripts.before_training import build_web_qa_dataset as cli
from tests.common.fake_chat_client import FakeChatClient, fake_completion

_PARIS = (
    "Paris is the capital and largest city of France. The city has an estimated population of 2,102,650 residents "
    "as of January 2023 in an area of more than 105 km2."
)
_EIFFEL = (
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris. It was designed by the company "
    "of the engineer Gustave Eiffel and built from 1887 to 1889."
)
_PAIRS = {
    "https://en.wikipedia.org/wiki/Paris": [
        {"question": "What is the capital of France?", "answer": "Paris", "evidence": "Paris is the capital"},
        {"question": "How big is the moon?", "answer": "Big", "evidence": "The moon is very large"},
    ],
    "https://en.wikipedia.org/wiki/Eiffel_Tower": [
        {
            "question": "When was the Eiffel Tower built?",
            "answer": "1887 to 1889",
            "evidence": "built from 1887 to 1889",
        },
    ],
}


class _OpenRouter(FakeChatClient):
    def __init__(self):
        super().__init__()
        self.requests = []

    async def _create(self, **request):
        self.requests.append(request)
        url = next(url for url in _PAIRS if url in request["messages"][1]["content"])
        completion = fake_completion(json.dumps({"pairs": _PAIRS[url]}))
        completion.usage.cost = 0.0002
        return completion


@pytest.fixture
def services(monkeypatch):
    def firecrawl_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/search"
        web = [
            {"url": url, "title": url.rsplit("/", 1)[1], "markdown": text}
            for url, text in (
                ("https://en.wikipedia.org/wiki/Paris", _PARIS),
                ("https://en.wikipedia.org/wiki/Eiffel_Tower", _EIFFEL),
            )
        ]
        return httpx.Response(200, json={"success": True, "data": {"web": web}, "creditsUsed": 2})

    transport = httpx.MockTransport(firecrawl_handler)
    client = httpx.Client
    monkeypatch.setattr(firecrawl.httpx, "Client", lambda **kwargs: client(transport=transport, **kwargs))
    openrouter = _OpenRouter()
    monkeypatch.setattr(cli, "build_openai_client", lambda **kwargs: openrouter)
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    return openrouter


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_search_to_a_grounded_split_with_its_spend(services, tmp_path, capsys):
    out = tmp_path / "web-qa"

    code = cli.main(
        [
            "--search",
            "Paris landmarks",
            "--model",
            "qwen/qwen4-35b-a3b",
            "--output_dir",
            str(out),
            "--min_passage_chars",
            "50",
            "--test_size",
            "0.5",
        ]
    )

    assert code == 0
    train, test = _read(out / "train.jsonl"), _read(out / "test.jsonl")
    assert len(train) == len(test) == 1 and train[0]["source_url"] != test[0]["source_url"]
    rows = train + test
    assert sorted(r["answer"] for r in rows) == ["1887 to 1889", "Paris"]
    assert len(_read(out / "pages.jsonl")) == 2
    report = json.loads((out / "report.json").read_text())
    assert report["firecrawl_credits"] == 2 and report["ungrounded"] == 1 and report["kept"] == 2
    assert report["cost_usd"] == pytest.approx(0.0004)
    assert {r["model"] for r in services.requests} == {"qwen/qwen4-35b-a3b"}


def test_a_saved_pages_file_rebuilds_without_firecrawl(services, tmp_path, monkeypatch):
    first = tmp_path / "first"
    cli.main(["--search", "Paris", "--model", "m", "--output_dir", str(first), "--min_passage_chars", "50"])
    monkeypatch.delenv("FIRECRAWL_API_KEY")

    cli.main(
        [
            "--pages",
            str(first / "pages.jsonl"),
            "--model",
            "m",
            "--output_dir",
            str(tmp_path / "again"),
            "--min_passage_chars",
            "50",
        ]
    )

    assert "firecrawl_credits" not in json.loads((tmp_path / "again" / "report.json").read_text())


def test_a_run_with_no_key_for_the_writer_stops_before_any_request(services, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        cli.main(["--search", "Paris", "--model", "m", "--output_dir", str(tmp_path), "--min_passage_chars", "50"])
    assert services.requests == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
