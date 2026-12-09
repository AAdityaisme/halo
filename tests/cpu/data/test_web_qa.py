#!/usr/bin/env python
"""``halo/data/web_qa.py``: pages split into passages, a chat model's pairs kept only when their evidence is in the
passage, duplicates dropped, rows shaped for SFT and online GRPO with provenance, and the spend capped and reported."""

import asyncio
import json
import types

import pytest

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import Passage, build_web_qa_rows, split_passages
from tests.common.fake_chat_client import FakeChatClient

_PARIS = (
    "Paris is the capital and largest city of France. It has an estimated population of 2,102,650 residents.\n\n"
    "The city is a major railway, highway and air-transport hub served by two international airports: "
    "Charles de Gaulle and Orly."
)
_PASSAGE = Passage(url="https://en.wikipedia.org/wiki/Paris", title="Paris", text=_PARIS)


def _reply(pairs: list[dict], cost: float = 0.001):
    message = types.SimpleNamespace(content=json.dumps({"pairs": pairs}), tool_calls=None)
    choice = types.SimpleNamespace(message=message, finish_reason="stop")
    usage = types.SimpleNamespace(prompt_tokens=300, completion_tokens=80, cost=cost)
    return types.SimpleNamespace(choices=[choice], usage=usage)


class _ScriptedClient(FakeChatClient):
    def __init__(self, replies):
        super().__init__()
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _build(client, passages, **kwargs):
    return asyncio.run(build_web_qa_rows(passages, client=client, model="qwen/qwen4-35b-a3b", **kwargs))


def test_split_passages_packs_paragraphs_up_to_the_cap_and_drops_fragments():
    paragraphs = [f"Paragraph {i} " + "word " * 48 for i in range(5)]
    page = WebPage("https://x.org/a", "A", "\n\n".join(p.strip() for p in paragraphs))
    menu = WebPage("https://x.org/menu", "Menu", "Home | About")

    passages = split_passages([page, menu], max_chars=600, min_chars=100)

    assert [p.text.count("Paragraph") for p in passages] == [2, 2, 1]
    assert all(len(p.text) <= 600 and p.url == "https://x.org/a" and p.title == "A" for p in passages)


def test_split_passages_skips_a_page_seen_twice_and_a_passage_repeated_across_pages():
    first = WebPage("https://x.org/a", "A", "Shared footer text that repeats on every page of the site.")
    again = WebPage("https://x.org/a", "A again", "Different body that should not appear at all here.")
    other = WebPage("https://x.org/b", "B", "Shared footer text that repeats on every page of the site.")

    assert [p.url for p in split_passages([first, again, other], max_chars=500, min_chars=10)] == ["https://x.org/a"]


def test_a_grounded_pair_becomes_an_sft_and_grpo_row_with_its_source():
    pair = {
        "question": "Which two international airports serve Paris?",
        "answer": "Charles de Gaulle and Orly",
        "evidence": "served by two international airports: Charles de Gaulle and Orly",
    }
    client = _ScriptedClient([_reply([pair], cost=0.002)])

    rows, report = _build(client, [_PASSAGE], pairs_per_passage=1)

    assert rows == [
        {
            "question": pair["question"],
            "prompt": [{"role": "user", "content": pair["question"]}],
            "answer": pair["answer"],
            "messages": [
                {"role": "user", "content": pair["question"]},
                {"role": "assistant", "content": pair["answer"]},
            ],
            "reference": f"{pair['answer']}\n\nSource passage ({_PASSAGE.url}):\n{_PARIS}",
            "evidence": pair["evidence"],
            "source_url": _PASSAGE.url,
            "source_title": "Paris",
        }
    ]
    assert report.kept == 1 and report.requests == 1 and report.cost_usd == pytest.approx(0.002)
    request = client.calls[0]
    assert request["model"] == "qwen/qwen4-35b-a3b"
    assert request["response_format"]["type"] == "json_schema"
    assert _PARIS in request["messages"][-1]["content"]


def test_a_pair_whose_evidence_is_not_in_the_passage_is_dropped():
    invented = {
        "question": "Who founded Paris?",
        "answer": "Julius Caesar",
        "evidence": "Caesar founded Lutetia in 52 BC",
    }
    client = _ScriptedClient([_reply([invented])])

    rows, report = _build(client, [_PASSAGE], pairs_per_passage=1)

    assert rows == [] and report.ungrounded == 1


def test_the_same_question_twice_is_kept_once():
    pair = {"question": "What is the capital of France?", "answer": "Paris", "evidence": "Paris is the capital"}
    twin = {**pair, "question": "  what is the capital of FRANCE "}
    client = _ScriptedClient([_reply([pair, twin])])

    rows, report = _build(client, [_PASSAGE], pairs_per_passage=2)

    assert len(rows) == 1 and report.duplicates == 1


def test_a_failed_request_or_unparseable_reply_is_counted_not_raised():
    garbled = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="not json"), finish_reason="stop")],
        usage=None,
    )
    client = _ScriptedClient([RuntimeError("upstream 502"), garbled])

    rows, report = _build(client, [_PASSAGE, _PASSAGE], pairs_per_passage=1, max_concurrency=1)

    assert rows == [] and report.failed == 2


def test_no_request_starts_once_the_budget_is_spent():
    pair = {"question": "What is the capital of France?", "answer": "Paris", "evidence": "Paris is the capital"}
    passages = [Passage(url=f"https://x.org/{i}", title="P", text=_PARIS) for i in range(3)]
    client = _ScriptedClient([_reply([pair], cost=0.6), _reply([pair], cost=0.6), _reply([pair], cost=0.6)])

    _, report = _build(client, passages, pairs_per_passage=1, max_concurrency=1, max_cost_usd=1.0)

    assert report.requests == 2 and report.skipped_over_budget == 1


def test_a_host_that_reports_no_cost_is_priced_by_its_tokens():
    pair = {"question": "What is the capital of France?", "answer": "Paris", "evidence": "Paris is the capital"}
    passages = [Passage(url=f"https://x.org/{i}", title="P", text=_PARIS) for i in range(3)]
    client = _ScriptedClient([_reply([pair], cost=None) for _ in passages])

    _, report = _build(
        client, passages, pairs_per_passage=1, max_concurrency=1, max_cost_usd=0.5, usd_per_million_tokens=(1000, 2000)
    )

    assert report.cost_usd == pytest.approx(2 * (300 * 1000 + 80 * 2000) / 1e6)
    assert report.requests == 2 and report.skipped_over_budget == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
