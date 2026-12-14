"""LUFFY-style group mixing: an off-policy episode replaces the last member of an all-failed group only."""

import json

import pytest

from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.off_policy_mix import (
    OFF_POLICY_KEY,
    load_off_policy_traces,
    mix_off_policy,
)

SYSTEM = "You are a research assistant."


def rollout(prompt: str, reward: float, error: str | None = None) -> RolloutResult:
    messages = [Message("system", SYSTEM), Message("user", prompt), Message("assistant", "Answer: unknown")]
    return RolloutResult(prompt=prompt, trajectory=Trajectory(messages=messages), total_reward=reward, error=error)


def episode(prompt: str, reward: float = 0.92, system: str = SYSTEM) -> dict:
    call = {"id": "c1", "type": "function", "index": 0, "function": {"name": "web_search", "arguments": "{}"}}
    return {
        "prompt": prompt,
        "total_reward": reward,
        "info": {"research": {"correct": True}},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": "1. page", "tool_call_id": "c1", "name": "web_search"},
            {"role": "assistant", "content": "Answer: x\nSources: https://a"},
        ],
    }


def test_all_failed_group_gets_trace_as_last_member():
    group = [rollout("q", -0.25) for _ in range(4)]
    mixed, count = mix_off_policy(group, 4, {"q": episode("q")})
    assert count == 1
    assert mixed[:3] == group[:3]
    last = mixed[3]
    assert last.total_reward == 0.92 and last.trajectory.total_reward == 0.92
    assert last.trajectory.info[OFF_POLICY_KEY] is True
    assert [m.role for m in last.trajectory.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert last.trajectory.messages[2].tool_calls == [
        {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    ]
    assert last.trajectory.messages[3].tool_call_id == "c1"
    assert last.counts_toward_baseline and last.trajectory.messages[2].token_ids is None


def test_group_with_any_on_policy_success_is_untouched():
    group = [rollout("q", -0.25), rollout("q", 0.0), rollout("q", 0.9), rollout("q", -0.1)]
    mixed, count = mix_off_policy(group, 4, {"q": episode("q")})
    assert count == 0 and mixed == group


def test_errored_member_leaves_group_untouched():
    group = [rollout("q", 0.0), rollout("q", 0.0, error="timeout"), rollout("q", 0.0), rollout("q", 0.0)]
    _, count = mix_off_policy(group, 4, {"q": episode("q")})
    assert count == 0


def test_only_groups_with_a_trace_mix_and_at_most_one_member_each():
    batch = [rollout("a", 0.0) for _ in range(8)] + [rollout("b", 0.0) for _ in range(8)]
    mixed, count = mix_off_policy(batch, 8, {"b": episode("b")})
    assert count == 1
    flags = [bool(r.trajectory.info.get(OFF_POLICY_KEY)) for r in mixed]
    assert flags == [False] * 15 + [True]


def test_mismatched_opening_is_refused():
    with pytest.raises(ValueError, match="opens differently"):
        mix_off_policy([rollout("q", 0.0)] * 2, 2, {"q": episode("q", system="another prompt")})


def test_ragged_batch_is_refused():
    with pytest.raises(ValueError, match="groups of"):
        mix_off_policy([rollout("q", 0.0)] * 3, 2, {})


def test_loader_rejects_duplicates_and_failed_traces(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text(json.dumps(episode("q")) + "\n" + json.dumps(episode("r")) + "\n")
    assert set(load_off_policy_traces(path)) == {"q", "r"}
    path.write_text(json.dumps(episode("q")) + "\n" + json.dumps(episode("q")) + "\n")
    with pytest.raises(ValueError, match="Two off-policy"):
        load_off_policy_traces(path)
    path.write_text(json.dumps(episode("q", reward=-0.2)) + "\n")
    with pytest.raises(ValueError, match="reward"):
        load_off_policy_traces(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
