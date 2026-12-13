# Grounded web research with Qwen3-4B

- Track — `ft-hf`. Best-use tracks — Modal, Firecrawl, OpenRouter.
- Base model — `Qwen/Qwen3-4B-Instruct-2507`. Candidate — [`Aadir88/qwen3-4b-web-research-grpo`](https://huggingface.co/Aadir88/qwen3-4b-web-research-grpo) at revision `412d89dd9ee2cfbc6159230b44bf643040b6b862` (stage-2 merge of `rft-2026-12-11/merged`).
- Team lead — @AAdityaisme. Public fork branch — [`AAdityaisme/halo@feat/final-submission`](https://github.com/AAdityaisme/halo/tree/feat/final-submission).
- Deadline — December 13, 11:59 PM PT.

## What changed

The `web_research` environment searches a frozen Firecrawl snapshot with BM25. The agent opens pages and cites evidence or answers `not stated`. The Halo grader checks answer correctness and whether a cited page the agent opened contains the reference answer or evidence. The environment reward includes penalties for wrong answers, fabricated citations and tool calls.

Stage 1 used environmental GRPO for 150 steps on the stage-1 web-research split, seed 7, on two Modal H100s. Trainer time was 129.45 minutes. Four stage-2 GRPO attempts on the hard split failed and collapsed to `not stated`. Identical rollouts left 85–99% of groups with tied rewards.

Stage 2 sampled eight rollouts for each hard training question from checkpoint 150. The environment grader selected 895 trajectories, including 188 correct abstentions. Halo trained rank-64 LoRA for two epochs on one H100 at a peak learning rate of `2e-5` and merged the adapter into checkpoint 150. [Stage-2 recipe and audit](stage2-rft.md).

## Results

Grounded accuracy in percent. Hard split results use six turns and 300 questions per split. Brackets show 95% Wilson intervals for seed 1. Base and checkpoint runs used seeds 1, 2 and 3.

| Condition | Stage-1 held-out | Stage-1 fresh | Hard held-out | Hard fresh |
|---|---:|---:|---:|---:|
| Qwen3-4B base | 13.5 | 15.2 | 29.7 [24.8, 35.1] | 43.0 [37.5, 48.7] |
| Base with stronger prompt | 45.1 | 40.4 | 39.0 | 47.7 |
| Base with forced first read | 71.2 | 73.9 | 25.3 | 32.0 |
| Base with oracle reads | | | 82.3 | 87.3 |
| Stage-1 GRPO checkpoint | | | 52.3 [46.7, 57.9] | 64.7 [59.1, 69.9] |
| Stage-2 RFT checkpoint | | | **59.7 [53.7, 64.7]** | **73.0 [67.7, 77.7]** |
| Nemotron-3 Ultra 550B | 77.5 | 75.0 | | |

Stage-1 Nemotron used 40 questions per split. The forced-read result on stage 1 motivated the hard split, which adds release-version distractors, multi-hop questions and absent evidence. On a seeded 100-item hard subset, Nemotron scored 64.0% [54.2, 72.7] and got 0 of 29 `not stated` items correct. The contamination check found 0/300 overlaps in each hard split.

Stage 2 and the base model ran in one Modal job. Stage 2 gained 7.3 points on held-out and 8.4 on fresh over stage 1, with every seed above the stage-1 mean. The gain came from `not stated` questions: the 66 absent-gold questions per split went from 20.0 to 40.3 correct on held-out and from 36.3 to 62.0 on fresh. Grounded answers on the 234 answerable questions went from 137 to 138–139 on held-out and stayed at 157–158 on fresh. On the seed-7 generated split, stage 2 scored 63.8% against 49.5% for stage 1 and 34.3% for the base.

| General capability | Base (%) | Stage 1 (%) | Stage 2 (%) |
|---|---:|---:|---:|
| IFEval strict | 86.0 | 85.3 | 87.3 |
| IFEval loose | 88.0 | 89.0 | 89.7 |
| MMLU-Pro | 66.6 | 67.4 | 66.8 |
| GSM8K | 94.0 | 93.8 | 93.4 |
| BFCL | 96.5 | 94.5 | 94.5 |

Base and stage 2 ran in one job on the same fixed samples. Stage 1 ran in an earlier job, where the base scored 87.3, 89.0, 67.4, 93.8 and 96.5. All capability differences fell within the base model's 95% Wilson intervals.

## Reproduce

```bash
EVAL_DATASET=Aadir88/halo-web-research-hard EVAL_REVISION=44bfb5551faba09bef90c60fa46145e0e69b55cf \
  bash examples/grpo/environmental/web_research/run.sh judge-eval --seed 1 --seed 2 --seed 3 --fresh-seed 7 "$MODEL"
```

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.1`). `judge-eval` installs vLLM 0.32.0 into the container if it is missing and serves the model with this launch line (`examples/grpo/environmental/web_research/run.sh:98-99`):

```bash
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --dtype auto \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes
```

Use `MODEL=Qwen/Qwen3-4B-Instruct-2507` for the base. For the checkpoint, use the local snapshot from `hf download Aadir88/qwen3-4b-web-research-grpo --revision 412d89dd9ee2cfbc6159230b44bf643040b6b862`. The script verifies the snapshot bundle hashes and uses vLLM 0.32.0 on one H100 in the public Halo hopper 1.3.1 image. Use `--fresh-seed N` to generate an additional split from the bundled release pack. The stage-1 recipe is `competition/stage1-grpo.yaml` and consumes the bundle's `stage1/train.jsonl` and `stage1/train_pages.jsonl`. The stage-2 recipe consumes selected hard-train trajectories.

## Platforms used

- Modal — Two H100s for GRPO and one H100 each for rollout sampling, LoRA SFT and evaluation.
- Firecrawl — Frozen web snapshot.
- OpenRouter — Nemotron-3 Ultra 550B baseline and Muse Ember 1.1 stage-1 question writing, both on the free tier.

The task uses English release documentation and release notes. Lexical evidence matching can miss valid paraphrases.

## Acknowledgment

- Rules read and accepted by: @AAdityaisme, 2026-12-12
