# Grounded web research with Qwen3-4B

- Track — `ft-hf`. Best-use tracks — Modal, Firecrawl, OpenRouter.
- Base model — `Qwen/Qwen3-4B-Instruct-2507`. Merged checkpoint — [Aadir88/qwen3-4b-web-research-grpo](https://huggingface.co/Aadir88/qwen3-4b-web-research-grpo), revision `REV_MODEL_TBD`.
- Team lead — @AAdityaisme. Public fork branch — [`AAdityaisme/halo@feat/final-merge`](https://github.com/AAdityaisme/halo/tree/feat/final-merge).
- Deadline — December 13, 11:59 PM PT.

## What changed

The `web_research` environment searches a frozen Firecrawl snapshot with BM25. The agent opens pages and cites evidence or answers `not stated`. The Halo grader checks answer correctness and whether a cited page the agent opened contains the reference answer or evidence. The environment reward includes penalties for wrong answers, fabricated citations and tool calls.

Stage 1 used environmental GRPO for 150 steps on the stage-1 web-research split, seed 7, on two Modal H100s. Trainer time was 129.45 minutes. Four stage-2 GRPO attempts on the hard split failed and collapsed to `not stated`. Identical rollouts left 85–99% of groups with tied rewards.

Stage 2 sampled eight rollouts for each hard training question from checkpoint 150. The environment grader selected 895 trajectories, including 188 correct abstentions. Halo trained rank-64 LoRA for two epochs on one H100 at a peak learning rate of `2e-5` and merged the adapter into checkpoint 150. [Stage-2 recipe and audit](stage2-rft.md).

Stage 3 produced three branches. s6a trained on the stage-2 rows plus deterministic gold-hop trajectories. ReST mix2 sampled new trajectories from stage 2 and retrained on a balanced mix. LUFFY checkpoint 8 continued stage 2 using training-only off-policy traces in failed rollout groups. [Full reproduction recipe](stage4-merge.md).

Stage 4 merges the post-training branches with [merge_soup.py](merge_soup.py) and [modal_merge.py](modal_merge.py).

<!-- merge-release:recipe -->
`ties-s6a60-r7m220-l820` combines task vectors relative to checkpoint 150 with weights 0.60 s6a, 0.20 ReST mix2, 0.20 LUFFY checkpoint 8. TIES trims each tensor to density 0.5, elects signs by weighted sum, takes a weighted disjoint mean at scale 1.0 and saves BF16 weights after FP32 computation.
<!-- /merge-release:recipe -->

## Results

<!-- merge-release:results -->
Grounded accuracy from the greedy judge harness with six turns, seeds 1–3 and generated split seed 7.

| Split | Base mean | Paired stage 2 | s6a | TIES merge |
|---|---:|---:|---:|---:|
| Held-out (300) | 29.7% | 179/180/178 (59.7%) | 213/211/210 (70.4%) | **232/232/234 (77.6%)** |
| Fresh (300) | 43.6% | 219/219/219 (73.0%) | 238/239/237 (79.3%) | **271/271/269 (90.1%)** |
| Generated seed 7 (70) | 34.3% | 44/43/43 (61.9%) | 49/49/49 (70.0%) | **63/64/62 (90.0%)** |

The independent greedy rerun measured held-out 232/234/233, fresh 271/270/271, generated seed 7 63/64/63. The gate recorded zero fabricated citations. The independent audit found zero direct training overlaps across ingredient data and one fresh gold URL as an incidental link in a Ruff search snippet shared by s6a and mix2.

Correct abstentions on absent-gold questions were held-out 59/58/59 of 66 versus 64 of 66 for s6a, fresh 65/65/66 of 66 versus 66 of 66 for s6a.

General capability measurements used the same samples for the base and the merge.

| Benchmark | Base (%) | Base 95% Wilson CI (%) | TIES merge (%) |
|---|---:|---:|---:|
| IFEval strict | 86.3 | 82.0–89.8 | 85.0 |
| IFEval loose | 88.3 | 84.2–91.5 | 88.3 |
| MMLU-Pro | 66.8 | 62.6–70.8 | 65.4 |
| GSM8K | 94.2 | 91.8–95.9 | 93.6 |
| BFCL | 96.5 | 93.0–98.3 | 96.5 |
<!-- /merge-release:results -->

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
