#!/usr/bin/env python
"""The web-QA recipe's OpenRouter judge on a recorded episode: its term parses through the environment arm's sources,
the grading prompt carries the page ``read_page`` returned beside the reference, and the reply prices the episode."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import yaml

from halo.inference.endpoints import DEFAULT_OPENROUTER_BASE_URL
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.judge import GenerativeJudge, grading_prompt
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, JudgeTerm, parse_reward_terms
from tests.common.repo import REPO_ROOT

RECIPE = REPO_ROOT / "examples/grpo/environmental/web_qa/qwen3-4b-web-qa-firecrawl.yaml"
PAGE = "# Eiffel Tower\nURL: https://en.wikipedia.org/wiki/Eiffel_Tower\n\nIt was constructed from 1887 to 1889."
EPISODE = ScoringSample(
    prompt=[{"role": "user", "content": "When was the Eiffel Tower built?"}],
    completion=[
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "read_page",
                        "arguments": json.dumps({"url": "https://en.wikipedia.org/wiki/Eiffel_Tower"}),
                    },
                }
            ],
        },
        {"role": "tool", "name": "read_page", "tool_call_id": "c1", "content": PAGE},
        {"role": "assistant", "content": "1887 to 1889"},
    ],
    final_answer="1887 to 1889",
    reference="1887 to 1889",
)


class _OpenRouter:
    def __init__(self, reply: str):
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._reply = reply

    async def _create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))],
            usage=SimpleNamespace(completion_tokens=40, cost=0.0001),
        )


def _grounded_term() -> JudgeTerm:
    raw = yaml.safe_load(RECIPE.read_text())["rewards"]
    terms = parse_reward_terms(raw, ENVIRONMENT_REWARD_SOURCES)
    return next(term for term in terms if isinstance(term, JudgeTerm))


def test_the_recipe_judge_reads_the_page_the_agent_read_on_openrouter():
    term = _grounded_term()
    assert (term.name, term.base_url, term.model) == ("grounded", DEFAULT_OPENROUTER_BASE_URL, "qwen/qwen4-35b-a3b")

    prompt = grading_prompt(term, EPISODE)

    assert "constructed from 1887 to 1889" in prompt and "<reference_answer>\n1887 to 1889" in prompt


@pytest.mark.parametrize(("verdict", "score"), [(10, 1.0), (5, 0.5), (0, 0.0)])
def test_the_supported_requirement_prices_the_episode(verdict, score):
    term = _grounded_term()
    judge = GenerativeJudge(term)
    client = _OpenRouter(json.dumps({"scores": {"supported": verdict}, "rationale": "read it"}))
    judge._client = client

    (result,) = asyncio.run(judge.score([EPISODE]))

    assert result.score == pytest.approx(score)
    assert result.metrics["judge/grounded/cost_usd"] == pytest.approx(0.0001)
    assert client.requests[0]["model"] == "qwen/qwen4-35b-a3b"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
