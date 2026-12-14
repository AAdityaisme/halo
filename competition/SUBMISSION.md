# Grounded web research with Qwen3-4B

- Track — `ft-hf`. Best-use tracks — Modal, Firecrawl, OpenRouter.
- Base model — `Qwen/Qwen3-4B-Instruct-2507`. Merged checkpoint — [Aadir88/qwen3-4b-web-research-grpo](https://huggingface.co/Aadir88/qwen3-4b-web-research-grpo), revision `b3326c90cd37ae6e35d5e9a77a4a8c59cadc2efc`.
- Team lead — @AAdityaisme. Public fork branch — [`AAdityaisme/halo@feat/final-submission`](https://github.com/AAdityaisme/halo/tree/feat/final-submission).
- Deadline — December 13, 11:59 PM PT.

## What changed

The `web_research` environment searches a frozen Firecrawl snapshot with BM25. The agent opens pages and cites evidence or answers `not stated`. The Halo grader checks answer correctness and whether a cited page the agent opened contains the reference answer or evidence. The environment reward includes penalties for wrong answers, fabricated citations and tool calls.

Stage 1 used environmental GRPO for 150 steps on the stage-1 web-research split, seed 7, on two Modal H100s. Trainer time was 129.45 minutes. Four stage-2 GRPO attempts on the hard split failed and collapsed to `not stated`. Identical rollouts left 85–99% of groups with tied rewards.

Stage 2 sampled eight rollouts for each hard training question from checkpoint 150. The environment grader selected 895 trajectories, including 188 correct abstentions. Halo trained rank-64 LoRA for two epochs on one H100 at a peak learning rate of `2e-5` and merged the adapter into checkpoint 150. [Stage-2 recipe and audit](stage2-rft.md).

Stage 3 produced four branches. Stage 3a, s6a, trained on the stage-2 rows plus deterministic gold-hop trajectories. Stage 3b, ReST mix2, sampled new trajectories from stage 2 and retrained on a balanced mix. Stage 3c, LUFFY checkpoint 8, continued stage 2 using training-only off-policy traces in failed rollout groups. Stage 3d, GRPO4, trains GRPO from s6a with an abstention penalty of `0.25`, producing the fourth merge ingredient at checkpoint 8. [Full reproduction recipe](stage4-merge.md).

Stage 4 merges the post-training branches with [merge_soup.py](merge_soup.py) and [modal_merge.py](modal_merge.py).

<!-- merge-release:recipe -->
`ties-s6a45-g425-r7m215-l815` combines task vectors relative to checkpoint 150 with weights 0.45 s6a, 0.25 GRPO4 checkpoint 8, 0.15 ReST mix2, 0.15 LUFFY checkpoint 8. TIES trims each tensor to density 0.5, elects signs by weighted sum, takes a weighted disjoint mean at scale 1.0 and saves BF16 weights after FP32 computation.
<!-- /merge-release:recipe -->

All training stages use Halo trainers. Environmental GRPO, LUFFY GRPO and GRPO on s6a use `whitehalo launch`, while RFT and the SFT branches invoke Halo’s SFT entrypoint directly. The tested merge module performs a weight-space post-step without a training loop.

## Results

<!-- merge-release:results -->
The paired gate used greedy decoding, six turns, seeds 1–3 and generated split seed 7.

| Split | Base mean | Stage 2 reference | Paired s6a60 | TIES merge | Merge lane screen (seed 1) |
|---|---:|---:|---:|---:|---:|
| Held-out (300) | 29.7% | 179/180/178 (59.7%) | 233/231/230 (77.1%) | **280/280/280 (93.3%)** | 281 (93.7%) |
| Fresh (300) | 43.6% | 219/219/219 (73.0%) | 266/271/270 (89.7%) | **276/275/275 (91.8%)** | 280 (93.3%) |
| Generated seed 7 (70) | 34.3% | 44/43/43 (61.9%) | 62/63/62 (89.0%) | **64/63/64 (91.0%)** | 64 (91.4%) |

Correct `not stated` counts by seed were held-out 65/65/65 of 66 (s6a60 58/58/59), fresh 63/61/63 of 66 (s6a60 66/65/66), generated seed 7 16/16/16 of 17 (s6a60 16/16/16). Mean tool calls were held-out 3.05, fresh 3.00, generated seed 7 3.27. The gate recorded 0 fabricated citations. A separate verifier agent that did not build the data found zero direct overlaps in training questions, read or cited gold URLs, gold spans, or releases. Its GRPO4 audit found one fresh gold URL inside a training-web snippet in a row-selection episode. The GRPO4 training rollouts were clean.

Against s6a60, fresh wrong answers on answerable items rose from 3.3 to 8.3 and turn-cap hits rose from 2.3 to 6.3 per seed. Correct fresh abstentions dropped by 3.3 per seed. 14/300 fresh replies in the audited seed put a sentence before `Answer:`. The grader accepted this format.

All general capability scores were within the base model's 95% Wilson intervals. [The general check](../examples/grpo/environmental/web_research/general_check/README.md) pins each dataset revision and the 1,500 item IDs (IFEval 300, MMLU-Pro 500, GSM8K 500, BFCL v3 200).

| Benchmark | Base (%) | Base 95% Wilson CI (%) | TIES merge (%) |
|---|---:|---:|---:|
| IFEval strict | 86.0 | 81.6–89.5 | 85.0 |
| IFEval loose | 88.3 | 84.2–91.5 | 87.7 |
| MMLU-Pro | 66.6 | 62.4–70.6 | 66.0 |
| GSM8K | 93.8 | 91.3–95.6 | 93.2 |
| BFCL | 96.5 | 93.0–98.3 | 97.0 |
<!-- /merge-release:results -->

## Reproduce

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`docker pull public.ecr.aws/whitecircle/halo:hopper-1.3.1`). Run from the checkout mounted at `/workspace`, the image's `PYTHONPATH`; mounted elsewhere, `judge-eval` fails with `ModuleNotFoundError: halo.data.sources`.

When `MODEL` is unset, `finetune.eval_command` scores the base model, `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. To score the submitted checkpoint, run:

```bash
MODEL=$(hf download Aadir88/qwen3-4b-web-research-grpo --revision b3326c90cd37ae6e35d5e9a77a4a8c59cadc2efc)
EVAL_DATASET=Aadir88/halo-web-research-hard EVAL_REVISION=061cb0f20e216d448cea9dda136915a9ece4a818 \
  bash examples/grpo/environmental/web_research/run.sh judge-eval --seed 1 --seed 2 --seed 3 --fresh-seed 7 "$MODEL" g425
```

Use one of two ways, never both:

1. **`judge-eval` alone.** It starts its own server with the launch line below. `hopper-1.3.1` ships without vLLM, so `judge-eval` installs `vllm==0.32.0` from PyPI into a venv first (network needed).
2. **Your own server.** Run the launch line with vLLM 0.32.0 on `PATH`, then run the command above with `VLLM_SERVER_URL=http://<host>:8000` (or `BASE_URL=http://<host>:8000/v1`). `judge-eval` then starts no server and installs nothing. Serve the same `$MODEL` path you pass to `judge-eval`, because it is the served model name.

```bash
vllm serve "$MODEL" --host 0.0.0.0 --port 8000 --dtype auto \
  --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes
```

`judge-eval` binds its own server to `127.0.0.1` (`examples/grpo/environmental/web_research/run.sh`, `serve`). Each run writes per-seed files to `$HARD/eval/<label>-<split>-s<seed>.json(l)` and summaries to `$HARD/eval/<label>-<split>.json`, so runs with different labels don't overwrite each other.


The script verifies the snapshot bundle hashes and uses vLLM 0.32.0 on one H100 in the public Halo hopper 1.3.1 image. Use `--fresh-seed N` to generate an additional split from the bundled release pack. The stage-1 recipe is `competition/stage1-grpo.yaml` and consumes the bundle's `stage1/train.jsonl` and `stage1/train_pages.jsonl`. The stage-2 recipe consumes selected hard-train trajectories.

Selection: I screened TIES recipes and linear blends on one seed of the held-out, fresh and generated seed-7 splits, then gated the winner over 3 seeds on the same splits, so the reported numbers carry some selection bias. Generated seeds 11 and 13 (180 items, made after the merge was chosen and never used to pick it) scored 168/180 (93.3%, one greedy seed; `runs/expo-merge-2026-12-13/REPORT.md`). A new `--fresh-seed N` is the cleanest check; any seed works.

Job variance: greedy decoding is not bit-exact across vLLM jobs. Three Modal jobs on this checkpoint gave held-out 280/280/280, 280/280/280 and 279/279/279, fresh 276/275/275, 280/280/280 and 278/280/279, and generated seed 7 64/63/64, 64/64/64 and 64/64/64. Expect about 1.5 points of job-to-job movement on fresh. The tables report the first job.

`run.command` is the stage-1 fine-tuning run as it ran: environmental GRPO on Modal, two H100s, seed 7, 150 steps, recipe `competition/stage1-grpo.yaml`. It needs a Modal token. The same recipe in the same layout (vLLM on GPU 0, trainer on GPU 1) runs without Modal through `RUN_RECIPE=competition/stage1-grpo.yaml bash examples/grpo/environmental/web_research/run.sh grpo-local`; that path was not used for the submitted run. The full training chain, with every stage's launcher, config, seed and data hash, is `competition/stage4-merge.md` (`finetune.recipe`). `finetune.command` is its last step, the TIES merge. Training seeds are listed per stage there; `result.seed` is the fresh eval seed. `finetune.eval_command` reproduces the scored result.

The judge reward in the example config `qwen3-4b-web-research.yaml` (Nebius) was not used by any submitted stage.

## Platforms used

- Modal — Two H100s for GRPO and one H100 each for rollout sampling, LoRA SFT, the TIES merges and evaluation. December Modal total: $183.77, including experiments that were not submitted. Code: [modal/launch.py](../examples/grpo/environmental/web_research/modal/launch.py), [modal_rft.py](modal_rft.py), [modal_synth.py](modal_synth.py), [modal_rest7.py](modal_rest7.py), [modal_luffy8.py](modal_luffy8.py), [modal_grpo4.py](modal_grpo4.py), [modal_merge.py](modal_merge.py), [modal_judge_eval.py](modal_judge_eval.py).
- Firecrawl — Frozen web snapshot: 2,795 credits for the hard snapshot (50 scrape jobs, 26 map calls; [dataset card](../examples/grpo/environmental/web_research/hard-dataset-card.md)) and 112 credits for the live-web trial of the submitted model. Code: [firecrawl.py](../halo/data/sources/firecrawl.py), [run.sh](../examples/grpo/environmental/web_research/run.sh) (`data`, `hard`).
- OpenRouter — Nemotron-3 Ultra 550B baseline and Muse Ember 1.1 stage-1 question writing, both on the free tier ($0). Code: [run.sh](../examples/grpo/environmental/web_research/run.sh) (`WRITER_MODEL`), [build_luffy8.py](build_luffy8.py).

The task uses English release documentation and release notes. Lexical evidence matching can miss valid paraphrases.

## Acknowledgment

- Rules read and accepted by: @AAdityaisme, 2026-12-12
