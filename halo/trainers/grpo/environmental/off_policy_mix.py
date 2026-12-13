"""LUFFY-style mixed-policy groups (arXiv 2504.14945): a verified off-policy episode joins a GRPO group whose
on-policy members all failed, so the group carries a learning signal.

The episode replaces the group's last member (at most 1 of G). It has no engine token ids, so the trainer's
single-row fallback re-tokenizes it with tool outputs masked, and with no sampling log-probs its row takes no IS
ratio; at one iteration per rollout the PPO ratio is exactly 1, so its tokens get the plain ``A * grad log pi``
gradient, unclipped."""

import json
from collections.abc import Sequence
from pathlib import Path

from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult

OFF_POLICY_KEY = "off_policy"
_MESSAGE_FIELDS = ("role", "content", "name", "tool_calls", "tool_call_id")


def _message(raw: dict) -> Message:
    fields = {key: raw[key] for key in _MESSAGE_FIELDS if raw.get(key) is not None}
    if "tool_calls" in fields:
        fields["tool_calls"] = [
            {key: call[key] for key in ("id", "type", "function")} for call in fields["tool_calls"]
        ]
    fields.setdefault("content", "")
    return Message(**fields)


def load_off_policy_traces(path: str | Path) -> dict[str, dict]:
    """Prompt -> episode (``prompt``, ``messages``, ``total_reward``, ``info``). A prompt may appear once, and an
    episode must have earned a positive reward: mixing in a failure would teach nothing a sibling does not."""
    traces: dict[str, dict] = {}
    with open(path) as handle:
        for line in handle:
            episode = json.loads(line)
            prompt = episode["prompt"]
            if prompt in traces:
                raise ValueError(f"Two off-policy episodes for one prompt: {prompt!r}")
            if not episode["total_reward"] > 0:
                raise ValueError(f"Off-policy episode for {prompt!r} has reward {episode['total_reward']}")
            if [m["role"] for m in episode["messages"][:2]] != ["system", "user"]:
                raise ValueError(f"Off-policy episode for {prompt!r} does not open with system and user turns")
            traces[prompt] = episode
    return traces


def off_policy_result(episode: dict) -> RolloutResult:
    messages = [_message(m) for m in episode["messages"]]
    info = {**episode.get("info", {}), OFF_POLICY_KEY: True}
    trajectory = Trajectory(messages=messages, total_reward=episode["total_reward"], done=True, info=info)
    return RolloutResult(
        prompt=episode["prompt"],
        trajectory=trajectory,
        episode_length=sum(m.role == "assistant" for m in messages),
        total_reward=episode["total_reward"],
        terminated_naturally=True,
    )


def off_policy_episode(result: RolloutResult) -> bool:
    return bool(result.trajectory is not None and result.trajectory.info.get(OFF_POLICY_KEY))


def _same_opening(result: RolloutResult, episode: dict) -> bool:
    opening = [(m.role, m.content) for m in result.trajectory.messages[:2]]
    return opening == [(m["role"], m["content"]) for m in episode["messages"][:2]]


def mix_off_policy(
    results: Sequence[RolloutResult], group_size: int, traces: dict[str, dict]
) -> tuple[list[RolloutResult], int]:
    """Replace the last member of each all-failed group that has an off-policy episode. A group is all-failed when
    every member counts toward the baseline and scored <= 0; one errored member leaves the group untouched."""
    if len(results) % group_size:
        raise ValueError(f"{len(results)} rollouts do not split into groups of {group_size}")
    if group_size < 2:
        raise ValueError("Mixing needs at least one on-policy member per group")
    mixed = list(results)
    count = 0
    for start in range(0, len(mixed), group_size):
        group = mixed[start : start + group_size]
        episode = traces.get(group[0].prompt)
        if episode is None or any(r.prompt != group[0].prompt for r in group):
            continue
        if not all(r.counts_toward_baseline and r.total_reward <= 0 for r in group):
            continue
        if not _same_opening(group[0], episode):
            raise ValueError(f"Off-policy episode for {group[0].prompt!r} opens differently from the rollout")
        mixed[start + group_size - 1] = off_policy_result(episode)
        count += 1
    return mixed, count
