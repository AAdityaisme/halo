"""Run paired zero-training controls through a registered Halo environment."""

import argparse
import asyncio
import itertools
import json
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any
from uuid import uuid4

from openai import AsyncOpenAI

from halo.entrypoints.generic_env_eval import build_column_examples
from halo.environments.episodes.episode_keys import solve_verdict
from halo.environments.episodes.messages import task_prompt
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.protocols.react import ReActEnvironment, parse_react_output
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import generation_control_fields, turn_from_chat_completion
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode
from halo.environments.rollouts.eval_runner import reject_answerless_examples, resolve_request_seed
from halo.environments.tasks.web_research import is_abstention
from halo.inference.openai_client import build_openai_client, chat_completion
from scripts.environments.inference.shortcut_policies import BUILTIN_POLICIES, Policy

DEFAULT_THRESHOLD = 0.5
CONDITIONS = ("base", "no_tools", "constant", "heuristic", "oracle")


def shortcut_gate(
    base: float, heuristic: float, oracle: float | None, threshold: float = DEFAULT_THRESHOLD
) -> tuple[float | None, str]:
    if oracle is None or oracle <= base:
        return None, "inconclusive"
    ratio = (heuristic - base) / (oracle - base)
    return ratio, "flag" if ratio >= threshold else "pass"


@dataclass
class AuditTurn:
    """One step of a policy. Only the prompt and the environment's observation are visible."""

    prompt: str
    messages: list[dict]
    tools: list[dict]
    react: bool
    index: int
    rollout: RolloutConfig
    effort: str | None
    seeds: Any
    client: AsyncOpenAI

    @property
    def observation(self) -> str:
        return str(self.messages[-1]["content"])

    def final(self, text: str) -> TurnGeneration:
        if self.react and not parse_react_output(text).has_final_answer and text.strip():
            text = f"Final Answer: {text}"
        return TurnGeneration(text, [], "", 0)

    def call(self, name: str, **arguments: Any) -> TurnGeneration:
        if self.react:
            return TurnGeneration(f"Action: {json.dumps({'name': name, 'arguments': arguments})}", [], "", 0)
        tool = {"id": uuid4().hex[:9], "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}
        return TurnGeneration("", [tool], "", 0)

    async def generate(
        self, *, tool: str | None = None, show_tools: bool = True, block_tools: bool = False,
        messages: list[dict] | None = None,
    ) -> TurnGeneration:
        routing = {}
        if show_tools and self.tools:
            routing["tools"] = self.tools
            if tool:
                routing["tool_choice"] = {"type": "function", "function": {"name": tool}}
            elif block_tools:
                routing["tool_choice"] = "none"
        completion = await chat_completion(
            self.client, model=self.rollout.model_name, messages=self.messages if messages is None else messages,
            temperature=self.rollout.temperature, top_p=self.rollout.top_p, max_tokens=self.rollout.max_tokens,
            timeout=self.rollout.request_timeout, seed=next(self.seeds),
            extra_body=generation_control_fields(self.rollout, self.effort), **routing,
        )
        result = turn_from_chat_completion(completion.model_dump(), self.rollout)
        if tool is not None:
            calls = [call for call in result.tool_calls if call["function"]["name"] == tool]
            result = replace(result, tool_calls=calls[:1])
        return result

    async def generate_final(self, *, show_tools: bool = False, instruct: bool = False) -> TurnGeneration:
        messages = self.messages
        if instruct:
            instruction = "Give your own final answer now without calling tools."
            if messages[0]["role"] == "system":
                messages = [{**messages[0], "content": f"{messages[0]['content']}\n\n{instruction}"}, *messages[1:]]
            else:
                messages = [{"role": "system", "content": instruction}, *messages]
        result = await self.generate(show_tools=show_tools, block_tools=True, messages=messages)
        return replace(result, text=self.final(result.text).text, tool_calls=[])

    async def expression(self) -> str:
        messages = [
            {"role": "system", "content": "Write a single calculator expression whose value is the answer. "
             "Return only the expression, with no explanation or markdown."},
            {"role": "user", "content": self.prompt},
        ]
        result = await self.generate(messages=messages, show_tools=False)
        return result.text.strip()


async def score_episode(
    env, example: dict, condition: str, policy: Policy, client: AsyncOpenAI, rollout: RolloutConfig,
    seed: int, row: int, success_threshold: float,
) -> bool:
    prompt = task_prompt(example["prompt"])
    context = example["context"]
    effort = bind_episode_effort(
        context, env, max_tokens=rollout.max_tokens, max_thinking_tokens=rollout.max_thinking_tokens,
        max_episode_tokens=rollout.max_episode_tokens, max_answer_tokens=rollout.max_answer_tokens,
    )
    seeds = (resolve_request_seed(seed, row, 0, request) for request in itertools.count())
    index = itertools.count()

    async def request(messages, turn_rollout, turn_effort):
        turn = AuditTurn(prompt, messages, env.get_tools_schema() or [], isinstance(env, ReActEnvironment),
                         next(index), turn_rollout, turn_effort.level, seeds, client)
        if condition == "base":
            return await turn.generate()
        if condition == "no_tools" and turn.index == 0:
            return await turn.generate_final(instruct=True)
        if condition == "heuristic":
            return await policy.heuristic(turn)
        if condition == "oracle":
            return await policy.oracle(turn, context)
        return turn.final(policy.constant)

    played = await play_episode(env, prompt, context, effort, request, rollout,
                                log_prefix=f"shortcut audit ({condition})", keep_lost=lambda _: False)
    trajectory = played.trajectory
    if trajectory.episode_invalid:
        raise RuntimeError(f"{condition} produced an invalid grade on row {row}: {example['id']}")
    solved = solve_verdict(env.rollout_metrics(trajectory))
    if solved is not None:
        return solved
    # Shaping terms (react's thought bonus and penalty) would hide a correct scripted answer.
    return env._grade_episode(trajectory, context).objective >= success_threshold


async def run_audit(env, examples, policy, client, rollout, *, workers, seed, threshold, success_threshold):
    conditions = CONDITIONS if policy.oracle is not None else CONDITIONS[:-1]
    semaphore = asyncio.Semaphore(workers)

    async def one(row, example, condition):
        async with semaphore:
            return await score_episode(env, example, condition, policy, client, rollout, seed, row, success_threshold)

    results = []
    for condition in conditions:
        results.append(await asyncio.gather(*(one(row, example, condition) for row, example in enumerate(examples))))
    items = [
        {"id": example["id"], **dict(zip(conditions, values, strict=True))}
        for example, values in zip(examples, zip(*results, strict=True), strict=True)
    ]
    return summarize(items, threshold)


def summarize(items: list[dict], threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Success counts, rates and the gate from per-item outcomes, one boolean per condition."""
    conditions = [condition for condition in CONDITIONS if condition in items[0]]
    counts = {condition: sum(item[condition] for item in items) for condition in conditions}
    rates = {condition: count / len(items) for condition, count in counts.items()}
    ratio, verdict = shortcut_gate(rates["base"], rates["heuristic"], rates.get("oracle"), threshold)
    return {
        "n": len(items), "success_counts": counts, "rates": rates, "shortcut_ratio": ratio,
        "warning_threshold": threshold, "verdict": verdict, "items": items,
    }


def markdown(report: dict) -> str:
    rates = report["rates"]
    cells = [f"{rates[key]:.1%}" if key in rates else "n/a" for key in CONDITIONS]
    ratio = report["shortcut_ratio"]
    return (
        "| Environment | Split | N | Base | No tools | Constant | Heuristic | Oracle | Ratio | Gate |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n"
        f"| {report['environment']} | {report['split']} | {report['n']} | {' | '.join(cells)} | "
        f"{'n/a' if ratio is None else f'{ratio:.3f}'} | {report['verdict']} |\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env_type", required=True, help="Registered Halo environment name.")
    parser.add_argument("--dataset", required=True, help="Hub dataset, local dataset directory or file.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--config", help="Hub dataset config.")
    parser.add_argument("--prompt_field", default="prompt")
    parser.add_argument("--answer_field", default="answer")
    parser.add_argument("--id_field", default="id")
    parser.add_argument("--context_fields", nargs="*", default=[])
    parser.add_argument("--env_kwargs", default="{}", help="JSON object passed to the environment.")
    parser.add_argument("--max_turns", type=int, help="Environment turn cap (default: the environment's own).")
    parser.add_argument("--label", help="Name of the split in the table (default: --split).")
    parser.add_argument("--policy_module", help="Importable module that exports policy and can register an environment.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api_key", default="EMPTY")
    parser.add_argument("--num_examples", type=int, default=50, help="Sample size. 0 uses the full split.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--success_threshold", type=float, default=1.0,
                        help="Grade objective needed when the environment exposes no solve verdict.")
    parser.add_argument("--output", type=Path, required=True, help="Output path prefix for .json and .md.")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or min(args.workers, args.max_tokens) < 1 or args.num_examples < 0:
        parser.error("require 0 < threshold <= 1, positive workers and max_tokens, and num_examples >= 0")
    return args


async def main():
    args = parse_args()
    env_type = args.env_type.lower()
    policy = import_module(args.policy_module).policy if args.policy_module else BUILTIN_POLICIES.get(env_type)
    if policy is None:
        raise SystemExit(f"{env_type} requires --policy_module")
    env_kwargs = json.loads(args.env_kwargs)
    if args.max_turns is not None:
        env_kwargs["max_turns"] = args.max_turns
    args.group_by = None
    examples = build_column_examples(args, sample_seed=args.seed if args.num_examples else None)
    if not examples:
        raise SystemExit("The split contains no eligible prompts")
    if not args.policy_module:
        if env_type == "web_research" and (
            not env_kwargs.get("web_snapshot") or any(
                not is_abstention(str(item["context"].get("answer"))) and not item["context"].get("source_url")
                for item in examples
            )
        ):
            policy = replace(policy, oracle=None, oracle_description=None)
        if any(item["context"].get("answer") is None for item in examples):
            policy = replace(policy, oracle=None, oracle_description=None)
    rollout = RolloutConfig(model_name=args.model, temperature=0.0, max_tokens=args.max_tokens)
    env = build_environment(env_type, env_kwargs)
    try:
        env.verify_backend()
        reject_answerless_examples(env, examples, args.answer_field)
        async with build_openai_client(base_url=args.base_url, api_key_override=args.api_key) as client:
            report = await run_audit(env, examples, policy, client, rollout, workers=args.workers, seed=args.seed,
                                     threshold=args.threshold, success_threshold=args.success_threshold)
    finally:
        env.close()
    report.update(environment=env_type, split=args.label or args.split, dataset=args.dataset, config=args.config, model=args.model,
                  seed=args.seed, max_tokens=args.max_tokens, temperature=rollout.temperature,
                  success_threshold=args.success_threshold, env_kwargs=env_kwargs, heuristic=policy.description,
                  constant=policy.constant, oracle=policy.oracle_description)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    Path(f"{args.output}.md").write_text(markdown(report))


if __name__ == "__main__":
    asyncio.run(main())
