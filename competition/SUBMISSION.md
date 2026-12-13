# Grounded web research with Qwen3-4B

- Track — `ft-hf`. Best-use tracks — Modal, Firecrawl, OpenRouter.
- Base model — `Qwen/Qwen3-4B-Instruct-2507`. Candidate — `ties-s6a60-r7m220-l820` at `halo-runs:merge5-2026-12-13/ties-s6a60-r7m220-l820` (also staged at `halo-runs:checkpoints/ties-s6a60-r7m220-l820`; HF upload pending by team lead, prior stage-2 checkpoint [`Aadir88/qwen3-4b-web-research-grpo`](https://huggingface.co/Aadir88/qwen3-4b-web-research-grpo) at revision `REV_MODEL_TBD`).
- Team lead — @AAdityaisme. Public fork branch — [`AAdityaisme/halo@feat/final-merge`](https://github.com/AAdityaisme/halo/tree/feat/final-merge).
- Deadline — December 13, 11:59 PM PT.

## What changed

The `web_research` environment searches a frozen Firecrawl snapshot with BM25. The agent opens pages and cites evidence or answers `not stated`. The Halo grader checks answer correctness and whether a cited page the agent opened contains the reference answer or evidence. The environment reward includes penalties for wrong answers, fabricated citations and tool calls.

Stage 1 used environmental GRPO for 150 steps on the stage-1 web-research split, seed 7, on two Modal H100s. Trainer time was 129.45 minutes. Four stage-2 GRPO attempts on the hard split failed and collapsed to `not stated`. Identical rollouts left 85–99% of groups with tied rewards.

Stage 2 sampled eight rollouts for each hard training question from checkpoint 150. The environment grader selected 895 trajectories, including 188 correct abstentions. Halo trained rank-64 LoRA for two epochs on one H100 at a peak learning rate of `2e-5` and merged the adapter into checkpoint 150. [Stage-2 recipe and audit](stage2-rft.md).

Stage 3 produced three branches. s6a trained on the stage-2 rows plus deterministic gold-hop trajectories. ReST mix2 sampled new trajectories from stage 2 and retrained on a balanced mix. LUFFY checkpoint 8 continued stage 2 using training-only off-policy traces in failed rollout groups. [Full reproduction recipe](stage4-merge.md).

Stage 4 (adopted candidate `ties-s6a60-r7m220-l820`) combines three complementary fine-tunes of stage-1 `checkpoint-150` via TIES task-vector merging ([merge_soup.py](merge_soup.py), [modal_merge.py](modal_merge.py)):
- Base anchor: `halo-runs:checkpoints/main/checkpoint-150`
- Sources and weights: `0.60` `synth6/s6a` (`halo-runs:synth6-2026-12-13/s6a/merged`, stage-2 RFT + 400 constructed multi-hop/recovery trajectories), `0.20` `rest7-mix2` (`halo-runs:checkpoints/rest7-2026-12-13-mix2/merged`, ReST round-2 balanced multi-hop/3+ tool-call mix), `0.20` `luffy8-c8` (`halo-runs:luffy8-2026-12-13/train/checkpoint-8`, LUFFY mixed-policy GRPO step 8 from stage-2 RFT)
- TIES settings: top-`density=0.5` magnitude trim per tensor, weighted sign election, weighted disjoint mean, `scale=1.0`, computed in `float32` and written in `bfloat16`.

## Results

Grounded accuracy in percent. Hard split results use six turns and 300 questions per split. Brackets show 95% Wilson intervals for seed 1. Base, checkpoint, and merged-candidate runs used seeds 1, 2 and 3.

| Condition | Stage-1 held-out | Stage-1 fresh | Hard held-out | Hard fresh |
|---|---:|---:|---:|---:|
| Qwen3-4B base | 13.5 | 15.2 | 29.7 [24.8, 35.1] | 43.6 |
| Base with stronger prompt | 45.1 | 40.4 | 39.0 | 47.7 |
| Base with forced first read | 71.2 | 73.9 | 25.3 | 32.0 |
| Base with oracle reads | | | 82.3 | 87.3 |
| Stage-1 GRPO checkpoint | | | 52.3 [46.7, 57.9] | 64.7 [59.1, 69.9] |
| Stage-2 RFT checkpoint | | | 59.7 [53.7, 64.7] | 73.0 [67.7, 77.7] |
| **TIES merge (`ties-s6a60-r7m220-l820`)** | | | **77.6 [72.2, 81.7]** | **90.1 [86.5, 93.1]** |
| Nemotron-3 Ultra 550B | 77.5 | 75.0 | | |

Stage-1 Nemotron used 40 questions per split. The forced-read result on stage 1 motivated the hard split, which adds release-version distractors, multi-hop questions and absent evidence. On a seeded 100-item hard subset, Nemotron scored 64.0% [54.2, 72.7] and got 0 of 29 `not stated` items correct. The contamination check found 0/300 overlaps in each hard split.

In the paired 3-seed gate job against stage 2 (`gate-ties-s6a60-r7m220-l820`), `ties-s6a60-r7m220-l820` gained **+17.89 pp** on held-out (**232/232/234** of 300 vs 179/180/178), **+17.11 pp** on fresh (**271/271/269** of 300 vs 219/219/219), and **+28.10 pp** on seed-7 generated (**63/64/62** of 70, **90.0%**, vs 44/43/43 for stage 2 and 34.3% for base), with **0.0%** fabricated citations across all splits and seeds and **0/70** contaminated generated items. Multi-hop grounded answers rose from **1/0/1** to **19/19/20** of 43 on held-out, from **6/6/6** to **49/51/49** of 63 on fresh, and from **0/0/0** to **11/12/10** of 14 on `gen-s7`. Correct `not stated` answers on the 66 absent-gold questions rose from 40/42/39 to **59/58/59** on held-out and from 62/62/62 to **65/65/66** on fresh. Mean tool calls moved from `2.00` to `2.60` (held-out), `2.67` (fresh), and `2.86` (`gen-s7`).

| General capability | Base (%) | Stage 1 (%) | Stage 2 (%) | `ties-s6a60-r7m220-l820` (%) |
|---|---:|---:|---:|---:|
| IFEval strict | 86.3 | 85.3 | 87.3 | 85.0 |
| IFEval loose | 88.3 | 89.0 | 89.7 | 88.3 |
| MMLU-Pro | 66.8 | 67.4 | 66.8 | 65.4 |
| GSM8K | 94.2 | 93.8 | 93.4 | 93.6 |
| BFCL | 96.5 | 94.5 | 94.5 | 96.5 |

Base and `ties-s6a60-r7m220-l820` ran in one job on the same fixed samples (base 95% Wilson CIs: IFEval strict 82.0–89.8, IFEval loose 84.2–91.5, MMLU-Pro 62.6–70.8, GSM8K 91.8–95.9, BFCL 93.0–98.3). Every capability score for `ties-s6a60-r7m220-l820` fell within the base model's 95% Wilson intervals.

The independent greedy rerun measured 232/234/233 held-out, 271/270/271 fresh and 63/64/63 on generated seed 7. The s6a fallback scored 213/211/210, 238/239/237 and 49/49/49. Held-out absent answers fell from 64/66 for s6a to 59/58/59 of 66 for the merge. Fresh absent answers fell from 66/66 to 65/65/66 of 66. The independent audit found zero direct contamination hits across ingredient training data. It found one fresh gold URL embedded in a Ruff search snippet shared by s6a and mix2.

## Reproduce

```bash
EVAL_DATASET=Aadir88/halo-web-research-hard EVAL_REVISION=REV_DATASET_TBD \
  bash examples/grpo/environmental/web_research/run.sh judge-eval --seed 1 --seed 2 --seed 3 --fresh-seed 7 "$MODEL"
```

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.1`). `judge-eval` installs vLLM 0.32.0 into the container if it is missing and serves the model with this launch line (`examples/grpo/environmental/web_research/run.sh:98-99`):

```bash
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --dtype auto \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes
```

Use `MODEL=Qwen/Qwen3-4B-Instruct-2507` for the base. For the checkpoint, use the local snapshot from `hf download Aadir88/qwen3-4b-web-research-grpo --revision REV_MODEL_TBD`. The script verifies the snapshot bundle hashes and uses vLLM 0.32.0 on one H100 in the public Halo hopper 1.3.1 image. Use `--fresh-seed N` to generate an additional split from the bundled release pack. The stage-1 recipe is `competition/stage1-grpo.yaml` and consumes the bundle's `stage1/train.jsonl` and `stage1/train_pages.jsonl`. The stage-2 recipe consumes selected hard-train trajectories.

## Platforms used

- Modal — Two H100s for GRPO and one H100 each for rollout sampling, LoRA SFT and evaluation.
- Firecrawl — Frozen web snapshot.
- OpenRouter — Nemotron-3 Ultra 550B baseline and Muse Ember 1.1 stage-1 question writing, both on the free tier.

The task uses English release documentation and release notes. Lexical evidence matching can miss valid paraphrases.

## Acknowledgment

- Rules read and accepted by: @AAdityaisme, 2026-12-12
