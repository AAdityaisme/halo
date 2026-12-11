# Grounded web research with Qwen3-4B

- Track — `ft-hf`. Best-use tracks — Modal, Firecrawl, OpenRouter.
- Base model — `Qwen/Qwen3-4B-Instruct-2507`. Submission — `main/checkpoint-150`.
- Team lead — TODO @github-handle. Public fork branch — TODO.
- Deadline — December 13, 11:59 PM PT.

## What changed

The `web_research` environment searches a frozen Firecrawl snapshot with BM25. The agent opens pages and cites evidence or answers `not stated`. The Halo grader checks answer correctness and whether a cited page the agent opened contains the reference answer or evidence. The environment reward includes penalties for wrong answers, fabricated citations and tool calls.

The submitted checkpoint used environmental GRPO for 150 steps on the stage-1 web-research split, seed 7, on two Modal H100s. Trainer time was 129.45 minutes. Four stage-2 GRPO attempts on the hard split failed and collapsed to `not stated`. Identical rollouts left 85–99% of groups with tied rewards.

## Results

Grounded accuracy in percent. Hard split results use six turns and 300 questions per split. Brackets show 95% Wilson intervals for seed 1. Base and checkpoint runs used seeds 1, 2 and 3.

| Condition | Stage-1 held-out | Stage-1 fresh | Hard held-out | Hard fresh |
|---|---:|---:|---:|---:|
| Qwen3-4B base | 13.5 | 15.2 | 29.7 [24.8, 35.1] | 43.0 [37.5, 48.7] |
| Base with stronger prompt | 45.1 | 40.4 | 39.0 | 47.7 |
| Base with forced first read | 71.2 | 73.9 | 25.3 | 32.0 |
| Base with oracle reads | | | 82.3 | 87.3 |
| Stage-1 GRPO checkpoint | | | **52.3 [46.7, 57.9]** | **64.7 [59.1, 69.9]** |
| Nemotron-3 Ultra 550B | 77.5 | 75.0 | | |

Stage-1 Nemotron used 40 questions per split. The forced-read result on stage 1 motivated the hard split, which adds release-version distractors, multi-hop questions and absent evidence. On a seeded 100-item hard subset, Nemotron scored 64.0% [54.2, 72.7] and got 0 of 29 `not stated` items correct. The contamination check found 0/300 overlaps in each hard split.

| General capability | Base (%) | Checkpoint (%) |
|---|---:|---:|
| IFEval strict | 87.3 | 85.3 |
| IFEval loose | 89.0 | 89.0 |
| MMLU-Pro | 67.4 | 67.4 |
| GSM8K | 93.8 | 93.8 |
| BFCL | 96.5 | 94.5 |

All capability differences fell within the reported confidence intervals.

## Reproduce

```bash
EVAL_DATASET=AAdityaisme/halo-web-research-hard EVAL_REVISION=TODO-dataset-revision \
  EVAL_ARGS='--temperature 0.8 --top_p 0.95' \
  bash examples/grpo/environmental/web_research/run.sh judge-eval --seed 1 --seed 2 --seed 3 "$MODEL"
```

Use `MODEL=Qwen/Qwen3-4B-Instruct-2507` for the base. For the checkpoint, use the local snapshot from `hf download AAdityaisme/qwen3-4b-web-research-grpo --revision TODO-model-revision`. The script verifies the snapshot bundle hashes and uses vLLM 0.32.0 on one H100 in the public Halo hopper 1.3.1 image. Use `--fresh-seed N` to generate an additional split from the bundled release pack. The logged training recipe is `competition/stage1-grpo.yaml`. Its inputs are the bundle's `stage1/train.jsonl` and `stage1/train_pages.jsonl`.

## Platforms used

- Modal — Two H100s for environmental GRPO and one H100 for checkpoint evaluation.
- Firecrawl — Frozen web snapshot.
- OpenRouter — Nemotron-3 Ultra 550B baseline and Muse Ember 1.1 stage-1 question writing, both on the free tier.

The task uses English release documentation and release notes. Lexical evidence matching can miss valid paraphrases.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
