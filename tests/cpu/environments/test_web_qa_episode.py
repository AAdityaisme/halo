#!/usr/bin/env python
"""The shipped web-QA recipe end to end through the eval runner, on recorded Firecrawl and OpenRouter replies: the policy
searches, reads the page and answers, and the episode is priced by the environment's grade and the grounded judge."""

import json
import types

import httpx
import pytest
import yaml

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.data.sources import firecrawl
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import eval_runner
from halo.environments.tools import web_pages
from halo.environments.tools import web_search as ws
from halo.rewards.scorers import judge as judge_module
from tests.common.fake_chat_client import FakeChatClient, chat_reply, scripted_chat
from tests.common.repo import REPO_ROOT

RECIPE = REPO_ROOT / "examples/grpo/environmental/web_qa/qwen3-4b-web-qa-firecrawl.yaml"
PAGE_URL = "https://en.wikipedia.org/wiki/Eiffel_Tower"
PAGE = "# Eiffel Tower\n\nThe tower was constructed from 1887 to 1889 as the entrance arch to the World's Fair."


@pytest.fixture
def firecrawl_http(monkeypatch):
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path == "/v2/search":
            web = [{"url": PAGE_URL, "title": "Eiffel Tower", "description": "Wrought-iron lattice tower in Paris."}]
            return httpx.Response(200, json={"success": True, "data": {"web": web}})
        metadata = {"title": "Eiffel Tower - Wikipedia", "sourceURL": PAGE_URL}
        return httpx.Response(200, json={"success": True, "data": {"markdown": PAGE, "metadata": metadata}})

    transport = httpx.MockTransport(handler)
    sync_client, async_client = httpx.Client, httpx.AsyncClient

    def request(method, url, **kwargs):
        with sync_client(transport=transport) as client:
            return client.request(method, url, **kwargs)

    monkeypatch.setattr(ws.httpx, "request", request)
    monkeypatch.setattr(ws.httpx, "AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    monkeypatch.setattr(firecrawl.httpx, "Client", lambda **kwargs: sync_client(transport=transport, **kwargs))
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    web_pages._scrape.cache_clear()
    return sent


class _OpenRouterJudge(FakeChatClient):
    def __init__(self, supported: int):
        super().__init__()
        self.supported = supported
        self.requests: list[dict] = []

    async def _create(self, **request):
        self.requests.append(request)
        reply = json.dumps(
            {"scores": {"supported": self.supported}, "rationale": "The page the agent read states it."}
        )
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=reply))],
            usage=types.SimpleNamespace(completion_tokens=30, cost=0.0002),
        )


def _call(call_id: str, name: str, arguments: dict) -> types.SimpleNamespace:
    fn = types.SimpleNamespace(name=name, arguments=json.dumps(arguments))
    return types.SimpleNamespace(id=call_id, function=fn)


def _turn(*calls) -> types.SimpleNamespace:
    return chat_reply(answer="", finish_reason="tool_calls", completion_tokens=8, tool_calls=list(calls))


@pytest.mark.parametrize(("supported", "reward"), [(10, 1.6), (5, 1.35), (0, 1.1)])
async def test_the_judge_prices_a_right_answer_by_its_source(firecrawl_http, monkeypatch, supported, reward):
    """A right answer earns the grade (1) and two paid tool calls (0.05 each); the judge's 0.5 weight then separates a
    sourced answer from a lucky one."""
    raw = yaml.safe_load(RECIPE.read_text())
    cfg = EnvironmentConfig(
        **{key: value for key, value in raw.items() if key in EnvironmentConfig.__dataclass_fields__}
    )
    env = build_environment(cfg.environment_type, cfg.to_env_config())
    judge = _OpenRouterJudge(supported)
    monkeypatch.setattr(judge_module, "build_openai_client", lambda **kwargs: judge)
    policy = [
        _turn(_call("c1", "web_search", {"query": "when was the Eiffel Tower built"})),
        _turn(_call("c2", "read_page", {"url": PAGE_URL})),
        chat_reply(answer="1887 to 1889", completion_tokens=5),
    ]
    monkeypatch.setattr(eval_runner, "chat_completion", scripted_chat(policy))
    example = {"prompt": "When was the Eiffel Tower built?", "context": {"answer": "1887 to 1889"}}

    results = await eval_runner.collect_results(
        env, [example], client=object(), rollout=RolloutConfig(model_name="policy", max_tokens=256)
    )

    assert [request.url.path for request in firecrawl_http] == ["/v2/search", "/v2/scrape"]
    assert json.loads(firecrawl_http[1].content)["url"] == PAGE_URL
    (grading,) = judge.requests
    assert grading["model"] == "qwen/qwen4-35b-a3b" and "constructed from 1887 to 1889" in json.dumps(grading)
    [[sample]] = [row["samples"] for row in results]
    assert sample["reward"] == pytest.approx(reward) and sample["success"] is True
    assert sample["stats"]["tool_calls"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
