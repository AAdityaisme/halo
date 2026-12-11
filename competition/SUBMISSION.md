# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: white-circle, nebius, openrouter, firecrawl, modal, lovable
- Team lead: TODO @github-handle
- Branch of the public fork that holds the final code: TODO (work)

## What changed and why

A small research agent that answers web questions only from pages it read. A new environment, `web_research`
(`halo/environments/tasks/web_research.py`), pays full credit for a right answer only when the agent cites a page it
opened that states the answer, charges a wrong answer more than "unknown", charges a cited URL no tool returned, and
prices every tool call. Its tools run on a frozen web (`halo/environments/tools/web_snapshot.py`): the pages Firecrawl
scraped, searched with BM25, so rollouts and reruns call no paid API and see the same pages. White Circle scores each
full trajectory against six policies as a reward term and a reward-hacking monitor. Qwen3-4B is trained with async
environmental GRPO on it, warm-started from LoRA SFT on teacher traces White Circle filtered.

## Result

TODO after the eval: grounded accuracy on held-out questions, base vs trained, 3 seeds, the conditions in
`result.conditions`; then the fresh items, accuracy, abstention, fabricated citations, and tool calls and tokens per
answer, one line each, from `run.sh report`.

## How to reproduce

```bash
EVAL_DATASET=TODO-hf-user/web-research-eval EVAL_REVISION=TODO-commit \
  bash examples/grpo/environmental/web_research/run.sh judge-eval TODO-hf-user/qwen3-4b-web-research
FRESH_SEED=11 EVAL_DATASET=... EVAL_REVISION=... bash examples/grpo/environmental/web_research/run.sh judge-eval MODEL
```

It runs in the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.1` with no Docker and no API key. One H100
serves the model with vLLM 0.32.0, installed into a venv on first use. The bundle is checked against
`bundle.sha256` before scoring. `FRESH_SEED` draws new items from the generator pack held out of training, and the
contamination check runs on them. Retraining: `bash examples/grpo/environmental/web_research/run.sh
grpo-hf` with the recipe in `run.config` (2 GPUs: one vLLM server, one trainer).

## What it builds on

Halo's environmental GRPO, its reward terms (environment, judge, White Circle) and its eval runner. Nothing published
by others.

## Limits

The frozen web is a few thousand pages, not the open web: the live-web row (`run.sh eval-live`) is the check on that.
English documentation and release notes only. The answer check is a string match plus a judge, so a right answer in
other words can score as wrong.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
