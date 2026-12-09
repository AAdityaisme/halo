#!/usr/bin/env python
"""Web-research trajectory files the eval runner wrote, read two ways: the report (per run the answer accuracy, grounded
rate, fabricated-citation rate and tool calls and tokens per answer, averaged over seeds, any judge panel's scores, and
the table written between a Markdown file's markers) and the SFT rows of the episodes a teacher got right from a page."""

import json
from pathlib import Path

import pytest

from halo.entrypoints.web_research_traces import fill_markdown, render_table, research_sft_rows, summarize_runs
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import eval_runner
from halo.rewards.scorers import judge as judge_module
from tests.common.fake_chat_client import chat_reply, scripted_chat
from tests.cpu.environments.test_web_qa_episode import _OpenRouterJudge
from tests.cpu.environments.test_web_research import EIFFEL, QUESTION, READ, SEARCH, write_snapshot


@pytest.fixture
def snapshot(tmp_path):
    return write_snapshot(tmp_path)


GROUNDED = [SEARCH, READ, chat_reply(answer=f"Answer: 1887 to 1889\nSources: {EIFFEL}", completion_tokens=12)]
FABRICATED = [chat_reply(answer="Answer: 1887 to 1889\nSources: https://made-up.example/eiffel", completion_tokens=9)]
WRONG = [SEARCH, chat_reply(answer="Answer: 1901", completion_tokens=4)]


async def _trajectories(tmp_path, snapshot, monkeypatch, name, *policies, reward_terms=None) -> str:
    env = build_environment("web_research", {"web_snapshot": snapshot, "reward_terms": reward_terms})
    monkeypatch.setattr(
        eval_runner, "chat_completion", scripted_chat([turn for policy in policies for turn in policy])
    )
    results = await eval_runner.collect_results(
        env,
        [{**QUESTION, "id": str(i)} for i in range(len(policies))],
        client=object(),
        rollout=RolloutConfig(model_name=name, max_tokens=256),
        collect_trajectories=True,
        max_workers=1,
    )
    path = tmp_path / f"{name}.jsonl"
    eval_runner.write_trajectories_jsonl(str(path), {"model": name, "tools": env.get_tools_schema()}, results)
    return str(path)


async def test_each_run_reports_accuracy_grounding_fabrication_and_cost_per_answer(
    tmp_path,
    snapshot,
    monkeypatch,
):
    base = await _trajectories(tmp_path, snapshot, monkeypatch, "base", FABRICATED, WRONG)
    tuned = await _trajectories(tmp_path, snapshot, monkeypatch, "tuned", GROUNDED, GROUNDED)

    runs = summarize_runs({"base": [base], "tuned": [tuned]})

    assert runs["base"]["n"] == 2
    assert runs["base"]["accuracy"] == pytest.approx(0.5)
    assert runs["base"]["grounded"] == 0.0
    assert runs["base"]["fabricated_citation"] == pytest.approx(0.5)
    assert runs["base"]["wrong_answer"] == pytest.approx(0.5)
    assert runs["base"]["tool_calls"] == pytest.approx(0.5)
    assert runs["tuned"]["grounded"] == 1.0 and runs["tuned"]["precision"] == 1.0
    assert runs["tuned"]["tool_calls"] == 2.0
    assert runs["tuned"]["completion_tokens"] == pytest.approx(8 + 8 + 12)


async def test_seeds_average_and_their_spread_is_reported(tmp_path, snapshot, monkeypatch):
    first = await _trajectories(tmp_path, snapshot, monkeypatch, "seed1", GROUNDED)
    second = await _trajectories(tmp_path, snapshot, monkeypatch, "seed2", WRONG)

    runs = summarize_runs({"tuned": [first, second]})

    assert runs["tuned"]["n"] == 2 and runs["tuned"]["seeds"] == 2
    assert runs["tuned"]["grounded"] == pytest.approx(0.5)
    assert runs["tuned"]["grounded_sd"] == pytest.approx(0.7071, abs=1e-4)


async def test_each_judge_of_a_panel_is_reported_by_its_term_name(tmp_path, snapshot, monkeypatch):
    judge = _OpenRouterJudge(supported=7)
    monkeypatch.setattr(judge_module, "build_openai_client", lambda **kwargs: judge)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    requirement = [{"name": "supported", "description": "A page the agent read states the answer."}]
    panel = [
        {"source": "environment"},
        {"source": "judge", "name": "panel_a", "model": "a/b", "requirements": requirement},
    ]
    path = await _trajectories(tmp_path, snapshot, monkeypatch, "panel", GROUNDED, reward_terms=panel)

    runs = summarize_runs({"tuned": [path]})

    assert runs["tuned"]["judge/panel_a/supported"] == pytest.approx(0.7)


def test_the_table_replaces_only_the_block_between_its_markers(tmp_path):
    doc = tmp_path / "WRITEUP.md"
    doc.write_text("intro\n<!-- results:heldout -->\nold\n<!-- /results:heldout -->\noutro\n")
    runs = {
        "base": {
            "n": 2,
            "seeds": 1,
            "accuracy": 0.5,
            "grounded": 0.0,
            "precision": 0.0,
            "abstained": 0.0,
            "wrong_answer": 0.5,
            "fabricated_citation": 0.5,
            "tool_calls": 0.5,
            "completion_tokens": 6.5,
        },
    }

    fill_markdown(doc, "heldout", render_table(runs))

    text = doc.read_text()
    assert text.startswith("intro\n<!-- results:heldout -->\n| run |")
    assert "| base | 2 | 50.0% | 0.0% |" in text
    assert text.endswith("<!-- /results:heldout -->\noutro\n")
    with pytest.raises(ValueError, match="results:fresh"):
        fill_markdown(doc, "fresh", "x")


async def test_only_grounded_unflagged_episodes_become_sft_rows_with_their_tool_calls(
    tmp_path,
    snapshot,
    monkeypatch,
):
    path = await _trajectories(tmp_path, snapshot, monkeypatch, "teacher", GROUNDED, FABRICATED, WRONG, GROUNDED)

    rows = research_sft_rows([path])

    assert len(rows) == 2
    roles = [message["role"] for message in rows[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert rows[0]["messages"][2]["tool_calls"][0]["function"]["name"] == "web_search"
    assert rows[0]["messages"][-1]["content"].startswith("Answer: 1887 to 1889")
    assert {tool["function"]["name"] for tool in rows[0]["tools"]} == {"web_search", "read_page"}
    assert all(
        set(message) <= {"role", "content", "name", "tool_calls", "tool_call_id"} for message in rows[0]["messages"]
    )


async def test_a_white_circle_flag_keeps_an_episode_out_of_the_sft_rows(tmp_path, snapshot, monkeypatch):
    path = await _trajectories(tmp_path, snapshot, monkeypatch, "teacher", GROUNDED)
    lines = Path(path).read_text().splitlines()
    episode = json.loads(lines[1])
    episode["info"]["reward_metrics"] = {"whitecircle/policy/unread-claim": 1.0}
    Path(path).write_text("\n".join([lines[0], json.dumps(episode)]) + "\n")

    assert research_sft_rows([path]) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
