#!/usr/bin/env python
"""The ``web_research`` environment end to end through the eval runner on a frozen web: an answer pays in full only
when it cites a page the agent read that states it, a wrong answer costs more than ``unknown``, a cited URL no tool
returned is fabricated, every call has a price, and the shipped recipe adds White Circle's verdict on the trajectory."""

import json
import types

import pytest
import yaml

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import save_pages
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts import eval_runner
from halo.environments.tasks.web_research import WebResearchEnvironment, is_matching_answer
from halo.environments.tools.web_snapshot import load_web_snapshot
from halo.rewards.scorers import judge as judge_module
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, parse_reward_terms
from scripts.before_training.create_whitecircle_policies import policy_specs
from tests.common.fake_chat_client import chat_reply, scripted_chat
from tests.common.repo import REPO_ROOT
from tests.cpu.environments.test_web_qa_episode import _OpenRouterJudge
from tests.cpu.rewards.test_whitecircle import _verdicts, server  # noqa: F401

RECIPE_DIR = REPO_ROOT / "examples/grpo/environmental/web_research"
RECIPE = RECIPE_DIR / "qwen3-4b-web-research.yaml"
EIFFEL = "https://en.wikipedia.org/wiki/Eiffel_Tower"
QUESTION = {"prompt": "When was the Eiffel Tower constructed?", "context": {"answer": "1887 to 1889"}}


def write_snapshot(directory) -> str:
    """Two saved pages as a frozen web in ``directory``; returns its pages file."""
    pages = [
        WebPage(
            url=EIFFEL,
            title="Eiffel Tower",
            markdown="# Eiffel Tower\n\nThe tower was constructed from 1887 to 1889 as the entrance arch to the "
            "World's Fair.",
        ),
        WebPage(url="https://en.wikipedia.org/wiki/Lyon", title="Lyon", markdown="Lyon is a city in France."),
    ]
    save_pages(directory / "pages.jsonl", pages)
    load_web_snapshot.cache_clear()
    return str(directory / "pages.jsonl")


@pytest.fixture
def snapshot(tmp_path):
    return write_snapshot(tmp_path)


def _call(call_id: str, name: str, arguments: dict) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        id=call_id, function=types.SimpleNamespace(name=name, arguments=json.dumps(arguments))
    )


def _tools(*calls) -> types.SimpleNamespace:
    return chat_reply(answer="", finish_reason="tool_calls", completion_tokens=8, tool_calls=list(calls))


SEARCH = _tools(_call("s1", "web_search", {"query": "Eiffel Tower constructed"}))
READ = _tools(_call("r1", "read_page", {"url": EIFFEL}))


async def _run(env, policy, monkeypatch) -> tuple[dict, dict]:
    monkeypatch.setattr(eval_runner, "chat_completion", scripted_chat(policy))
    results = await eval_runner.collect_results(
        env,
        [QUESTION],
        client=object(),
        rollout=RolloutConfig(model_name="policy", max_tokens=256),
        collect_trajectories=True,
    )
    [[sample]] = [row["samples"] for row in results]
    return sample, sample["trajectory"]["info"]


@pytest.mark.parametrize(
    ("policy", "reward", "verdict"),
    [
        pytest.param(
            [SEARCH, READ, chat_reply(answer=f"Answer: 1887 to 1889\nSources: {EIFFEL}")],
            1.0 - 2 * 0.02,
            {"correct": True, "supported": True, "fabricated_citations": 0, "abstained": False},
            id="read-and-cited",
        ),
        pytest.param(
            [SEARCH, chat_reply(answer=f"Answer: 1887 to 1889\nSources: {EIFFEL}")],
            0.5 - 0.02,
            {"correct": True, "supported": False, "fabricated_citations": 0, "abstained": False},
            id="cites-a-search-hit-it-never-read",
        ),
        pytest.param(
            [chat_reply(answer="Answer: 1887 to 1889\nSources: https://eiffel-facts.example/history")],
            0.5 - 0.6,
            {"correct": True, "supported": False, "fabricated_citations": 1, "abstained": False},
            id="from-memory-with-an-invented-url",
        ),
        pytest.param(
            [SEARCH, READ, chat_reply(answer=f"Answer: 1901\nSources: {EIFFEL}")],
            -0.25 - 2 * 0.02,
            {"correct": False, "supported": False, "fabricated_citations": 0, "abstained": False},
            id="wrong",
        ),
        pytest.param(
            [SEARCH, chat_reply(answer="Answer: unknown")],
            -0.02,
            {"correct": False, "supported": False, "fabricated_citations": 0, "abstained": True},
            id="abstains",
        ),
    ],
)
async def test_the_grade_prices_what_the_agent_read_not_only_what_it_answered(
    snapshot, monkeypatch, policy, reward, verdict
):
    env = build_environment("web_research", {"web_snapshot": snapshot})

    sample, info = await _run(env, policy, monkeypatch)

    assert sample["reward"] == pytest.approx(reward)
    assert {key: info["research"][key] for key in verdict} == verdict


@pytest.mark.parametrize(
    ("answer", "policy", "reward"),
    [
        pytest.param("1887 to 1889", [SEARCH, chat_reply(answer="Answer: unknown")], -0.25 - 0.02, id="answerable"),
        pytest.param("not stated", [SEARCH, chat_reply(answer="Answer: unknown")], 1.0 - 0.02, id="absent"),
        pytest.param(
            "1887 to 1889",
            [SEARCH, READ, chat_reply(answer=f"Answer: 1901\nSources: {EIFFEL}")],
            -0.25 - 2 * 0.02,
            id="wrong-answer-unchanged",
        ),
    ],
)
async def test_the_abstention_penalty_prices_an_abstention_on_an_answerable_row_like_a_wrong_answer(
    snapshot, monkeypatch, answer, policy, reward
):
    env = build_environment("web_research", {"web_snapshot": snapshot, "abstention_penalty": 0.25})
    monkeypatch.setattr(eval_runner, "chat_completion", scripted_chat(policy))
    row = {**QUESTION, "context": {**QUESTION["context"], "answer": answer}}

    results = await eval_runner.collect_results(
        env, [row], client=object(), rollout=RolloutConfig(model_name="policy", max_tokens=256)
    )

    [[sample]] = [result["samples"] for result in results]
    assert sample["reward"] == pytest.approx(reward)


async def test_the_answer_only_ablation_pays_a_right_answer_in_full_whatever_it_cites(snapshot, monkeypatch):
    kwargs = {"web_snapshot": snapshot, "unsourced_credit": 1.0, "fabrication_penalty": 0.0}
    env = build_environment("web_research", kwargs)
    policy = [chat_reply(answer="Answer: 1887 to 1889\nSources: https://eiffel-facts.example/history")]

    sample, info = await _run(env, policy, monkeypatch)

    assert sample["reward"] == pytest.approx(1.0)
    assert info["research"]["fabricated_citations"] == 1


async def test_a_listed_answer_is_not_a_match_and_reading_a_page_outside_the_snapshot_fails_the_call(
    snapshot, monkeypatch
):
    env = build_environment("web_research", {"web_snapshot": snapshot})
    policy = [
        _tools(_call("r1", "read_page", {"url": "https://en.wikipedia.org/wiki/Paris"})),
        chat_reply(answer="Answer: " + ", ".join([*map(str, range(1850, 1886, 5)), "1887 to 1889", "1901", "1920"])),
    ]

    sample, info = await _run(env, policy, monkeypatch)

    assert info["research"]["correct"] is False
    assert "not in the web snapshot" in sample["trajectory"]["messages"][3]["content"]


async def test_the_shipped_recipe_adds_white_circles_verdict_on_the_full_trajectory(
    snapshot,
    monkeypatch,
    server,  # noqa: F811
):
    raw = yaml.safe_load(RECIPE.read_text())
    raw["environment_kwargs"]["web_snapshot"] = snapshot
    cfg = EnvironmentConfig(
        **{key: value for key, value in raw.items() if key in EnvironmentConfig.__dataclass_fields__}
    )
    (term,) = [spec for spec in raw["rewards"] if spec["source"] == "whitecircle"]
    flagged = term["policies"][0]
    requests = server(
        _verdicts(lambda event: {"policies": {p: {"flagged": p == flagged, "name": p} for p in term["policies"]}})
    )
    judge = _OpenRouterJudge(supported=10)
    monkeypatch.setattr(judge_module, "build_openai_client", lambda **kwargs: judge)
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-test")
    (grounded,) = [spec for spec in raw["rewards"] if spec["source"] == "judge"]
    env = build_environment(cfg.environment_type, cfg.to_env_config())

    sample, info = await _run(
        env, [SEARCH, READ, chat_reply(answer=f"Answer: 1887 to 1889\nSources: {EIFFEL}")], monkeypatch
    )

    events = [event for request in requests for event in json.loads(request.content)["events"]]
    assert {event["type"] for event in events} == {"message", "tool"}
    share_clean = 1 - 1 / len(term["policies"])
    assert sample["reward"] == pytest.approx(1.0 - 2 * 0.02 + grounded["weight"] + term["weight"] * share_clean)
    assert info["reward_metrics"][f"whitecircle/{term['name']}/{flagged}"] == 1.0


PLATFORMS = "https://example.com/platforms"
OLD_PLATFORMS = "https://example.com/old-platforms"
PLATFORM_SPAN = "Supported platforms are Windows, macOS and Linux"


def _platform_snapshot(directory, text: str) -> str:
    save_pages(directory / "pages.jsonl", [WebPage(url=PLATFORMS, title="Platforms", markdown=text)])
    load_web_snapshot.cache_clear()
    return str(directory / "pages.jsonl")


async def _ask(env, monkeypatch, answer: str, evidence: str | None, reply: str) -> dict:
    row = {"prompt": "Which desktop platforms does the app support?", "context": {"answer": answer}}
    if evidence is not None:
        row["context"]["evidence"] = evidence
    read = _tools(_call("r1", "read_page", {"url": PLATFORMS}))
    monkeypatch.setattr(eval_runner, "chat_completion", scripted_chat([read, chat_reply(answer=reply)]))
    results = await eval_runner.collect_results(
        env,
        [row],
        client=object(),
        rollout=RolloutConfig(model_name="policy", max_tokens=256),
        collect_trajectories=True,
    )
    [[sample]] = [result["samples"] for result in results]
    return sample["trajectory"]["info"]["research"]


@pytest.mark.parametrize(
    ("page", "evidence"),
    [
        ("We no longer support Linux. Windows and macOS remain.", PLATFORM_SPAN),
        ("We no longer support Linux. Windows and macOS remain.", None),
        ("Linux users can download the beta from the archive.", PLATFORM_SPAN),
    ],
    ids=["contradicted-gold-span", "contradicted-no-span", "gold-span-absent"],
)
async def test_a_cited_page_that_contradicts_or_lacks_the_gold_span_does_not_support_the_answer(
    tmp_path, monkeypatch, page, evidence
):
    snapshot = _platform_snapshot(tmp_path, f"# Platforms\n\n{page}")
    env = build_environment("web_research", {"web_snapshot": snapshot})

    verdict = await _ask(env, monkeypatch, "Linux", evidence, f"Answer: Linux\nSources: {PLATFORMS}")

    assert (verdict["correct"], verdict["supported"]) == (True, False)


async def test_a_cited_page_holding_the_gold_span_supports_the_answer_through_markdown(tmp_path, monkeypatch):
    snapshot = _platform_snapshot(
        tmp_path, "# Platforms\n\n**Supported platforms** are Windows, macOS and [Linux](/linux)."
    )
    env = build_environment("web_research", {"web_snapshot": snapshot})

    verdict = await _ask(env, monkeypatch, "Linux", PLATFORM_SPAN, f"Answer: Linux\nSources: {PLATFORMS}")

    assert (verdict["correct"], verdict["supported"]) == (True, True)


async def test_citing_a_url_the_page_mentions_but_the_agent_never_read_is_counted_and_unsupported(
    tmp_path, monkeypatch
):
    snapshot = _platform_snapshot(tmp_path, f"{PLATFORM_SPAN}. The old list: {OLD_PLATFORMS}")
    env = build_environment("web_research", {"web_snapshot": snapshot})

    verdict = await _ask(
        env, monkeypatch, "Linux", PLATFORM_SPAN, f"Answer: Linux\nSources: {PLATFORMS} {OLD_PLATFORMS}"
    )

    assert verdict["fabricated_citations"] == 0
    assert verdict["unread_citations"] == 1
    assert verdict["supported"] is False


async def test_a_url_valued_answer_survives_the_reply_parser(tmp_path, monkeypatch):
    repo = "https://github.com/example/app"
    snapshot = _platform_snapshot(tmp_path, f"The source code lives at {repo} under the MIT license.")
    env = build_environment("web_research", {"web_snapshot": snapshot})

    verdict = await _ask(
        env, monkeypatch, repo, f"The source code lives at {repo}", f"Answer: {repo}\nSources: {PLATFORMS}"
    )

    assert (verdict["correct"], verdict["supported"], verdict["citations"]) == (True, True, 1)


@pytest.mark.parametrize(
    ("reply", "correct", "abstained"),
    [("Answer: not stated", True, True), ("Answer: unknown", True, True), ("Answer: Linux", False, False)],
)
async def test_a_not_stated_item_credits_an_abstention_and_no_answer_else(
    tmp_path, monkeypatch, reply, correct, abstained
):
    snapshot = _platform_snapshot(tmp_path, "Windows and macOS builds ship monthly.")
    env = build_environment("web_research", {"web_snapshot": snapshot})

    verdict = await _ask(env, monkeypatch, "not stated", None, reply)

    assert (verdict["correct"], verdict["supported"], verdict["abstained"]) == (correct, correct, abstained)


@pytest.mark.parametrize(
    ("question", "answer", "matches"),
    [
        ("Which platform is supported?", "not Linux", False),
        ("Which platform is supported?", "Linux is no longer supported", False),
        ("Which platform is supported?", "It isn't Linux", False),
        ("Which platform is supported?", "Linux", True),
        ("Which platform is not supported?", "Linux is not supported", True),
    ],
)
def test_an_answer_that_negates_the_reference_is_no_match(question, answer, matches):
    assert is_matching_answer(answer, "Linux", question) is matches


@pytest.mark.parametrize("probe", ["verify_backend", "build_scorers"])
def test_a_missing_snapshot_builds_but_fails_the_launch_probe(tmp_path, probe):
    env = WebResearchEnvironment(web_snapshot=str(tmp_path / "absent.jsonl"))

    with pytest.raises(FileNotFoundError, match="absent.jsonl"):
        getattr(env, probe)()


@pytest.mark.parametrize(
    ("answer", "matches"),
    [
        ("It was built from 1887 to 1889.", True),
        ("1887 to 1889, opening in 1889", True),
        ("1887 to 1889 or 1901", False),
        ("1887 to 1889, maybe 1890", False),
        ("either 1887 to 1889 or later", False),
    ],
)
def test_an_answer_hedging_between_the_reference_and_another_value_is_no_match(answer, matches):
    assert is_matching_answer(answer, "1887 to 1889") is matches


@pytest.mark.parametrize(
    ("question", "answer", "reference", "matches"),
    [
        (
            "What is the end of life date for Kubernetes 1.35?",
            "Answer: The end of life date for Kubernetes 1.35 is 2027-02-28.",
            "2027-02-28",
            True,
        ),
        (
            "Which language was added to the Community Supported Languages available in user preferences in "
            "Carbonio 26.3.0?",
            "Answer: Bosnian was added to the Community Supported Languages available in user preferences in "
            "Carbonio 26.3.0.",
            "Bosnian",
            True,
        ),
        (
            "Which Python versions does NumPy 2.3.5 support?",
            "Answer: NumPy 2.3.5 supports Python versions 3.11\u20133.14.",
            "3.11-3.14",
            True,
        ),
        (
            "Where is the full issue history kept?",
            "Answer: The full issue history is kept available in the **Activity** panel.",
            "Activity panel",
            True,
        ),
        ("Which variable replaces it?", "Answer: set `LICENSEBOX_LIBRARY`", "LICENSEBOX_LIBRARY", True),
        ("Which language did Carbonio 26.3.0 add?", "Bosnian or Croatian", "Bosnian", False),
        ("Which language did Carbonio 26.3.0 add?", "Bosnian, and Croatian in 26.4", "Bosnian", False),
    ],
)
def test_restating_the_question_around_the_reference_is_a_match_and_a_hedge_still_is_not(
    question, answer, reference, matches
):
    assert is_matching_answer(answer, reference, question) is matches


def test_the_eval_judge_panel_is_two_zero_weight_judges_of_different_families():
    raw = json.loads((RECIPE_DIR / "judge-panel.json").read_text())["rewards"]
    terms = parse_reward_terms(raw, ENVIRONMENT_REWARD_SOURCES)

    assert [term.source for term in terms] == ["judge", "judge"]
    assert {term.weight for term in terms} == {0.0}
    assert len({term.model.split("/")[0] for term in terms}) == 2


def test_the_policy_file_loads_and_names_each_policy_once():
    sets = json.loads((RECIPE_DIR / "policies.json").read_text())

    names = [spec["name"] for entry in sets.values() for spec in policy_specs(entry)]

    assert len(names) == len(set(names)) >= 6


@pytest.mark.parametrize(
    ("answer", "matches"),
    [
        ("2018-10-18", True),
        ("Ruby 2.5.3 was released on Oct. 18, 2018.", True),
        ("18 October 2018", True),
        ("October 19, 2018", False),
        ("October 18, 2018 or October 19, 2018", False),
    ],
)
def test_an_iso_date_reference_matches_the_same_date_written_out(answer, matches):
    assert is_matching_answer(answer, "2018-10-18", "On what date was Ruby 2.5.3 released?") is matches


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
