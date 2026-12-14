# Reproduce ties-s6a45-g425-r7m215-l815

Use the public Halo hopper 1.3.1 image for evaluation and the launchers below for training. Run from the checkout root. The Modal launchers use the volume `halo-runs` and fixed destinations. For a new training run, use an isolated Modal environment with its own volume of that name. The existing volume contains the reference weights. Recompute hashes after retraining. Sampling and GPU training can change the bytes across runs, so use the reference data and checkpoints when reproducing the exact merge.

## Inputs and stage 1

Set `DATASET_REVISION` to the released dataset commit, staged as `061cb0f20e216d448cea9dda136915a9ece4a818`. Set `MODEL_REVISION` to the released model commit, staged as `b3326c90cd37ae6e35d5e9a77a4a8c59cadc2efc`.

```bash
export HARD=$(hf download Aadir88/halo-web-research-hard --repo-type dataset --revision "$DATASET_REVISION")
export JUDGE_DATASET_DIR="$HARD"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export REPRO="$PWD/data/merge-repro"
mkdir -p "$REPRO" data/web-research
(cd "$HARD" && sha256sum --check "$OLDPWD/examples/grpo/environmental/web_research/hard-bundle.sha256")
(cd "$HARD" && sha256sum --ignore-missing --check SHA256SUMS)
cp "$HARD"/stage1/{train.jsonl,train_pages.jsonl} data/web-research/
cp "$HARD"/{test.jsonl,pages.jsonl} data/web-research/

modal_run() { uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run "$@"; }
modal_volume() { uvx --from modal modal volume "$@"; }
BASE=$(hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554)
modal_volume put halo-runs "$BASE" checkpoints/base-qwen
uv run --no-project --with 'modal==1.7.0' --with pyyaml python - <<'PY'
import modal
import yaml
from examples.grpo.environmental.web_research.modal import launch

stage = launch.PLANS["full"][1]
recipe = yaml.safe_load(launch.run_recipe(stage, stage.steps))
recipe["model_name_or_path"] = "/mnt/halo/checkpoints/base-qwen"
with modal.enable_output(), launch.app.run(detach=True):
    result = launch.grpo.remote(stage.name, yaml.safe_dump(recipe), 6 * 3600)
    raise SystemExit(result["returncode"])
PY
```

The environmental-reward configuration is recorded in [stage1-grpo.yaml](stage1-grpo.yaml). The full plan uses seed 7, 150 steps, eight generations per group, one H100 for serving and one H100 for training. It writes `checkpoints/main/checkpoint-150`. The stage-1 training rows and pages have SHA-256 `073709d0b1b1c9cc359fc0474368a079de308f0f077d191929f25bd22b66dfd6` and `b3139e402eff6b43dfc515807d78d626c57bc511787476fb4c1db00a7eeddfa8`.

## Stage 2 · RFT

Follow the [stage-2 sampling and selection audit](stage2-rft.md) or use the released SFT corpus for the reference run. The reference sampling job used eight draws per hard training question with seed 7. Its 895 rows have SHA-256 `5388873dd3a24b1d78bd9272cb6e177bf6752fc93805cc9ac087210950518c9f`.

```bash
modal_run competition/modal_rft.py --stage sample
modal_run competition/modal_rft.py --stage train \
  --sft-sha256 5388873dd3a24b1d78bd9272cb6e177bf6752fc93805cc9ac087210950518c9f
```

The [stage-2 recipe](stage2-rft.yaml) trains rank-64 LoRA for two epochs with seed 7 and peak learning rate `2e-5`, then merges into checkpoint 150. Output is `checkpoints/rft-2026-12-11/merged`.

## Stage 3 · Four ingredients

### Stage 3a · s6a

[The s6a reproduction recipe](stage3-synth.md#how-to-reproduce) constructs 431 candidates deterministically, then mixes 400 with the 895 stage-2 rows at seed 7. With the exact released mix, skip directly to training.

```bash
modal_volume put halo-runs "$HARD/stage3/s6a.jsonl" synth6-2026-12-13/data/s6a.jsonl
modal_run competition/modal_synth.py --stage train --mix s6a \
  --sft-sha256 5c82394ae49ff7176e984a0d46a558a5c3a066440b8f391d52a5983205ea178d
```

The [synth6 recipe](synth6.yaml) uses checkpoint 150 and seed 7. Output is `synth6-2026-12-13/s6a/merged`.

### Stage 3b · ReST round 2, mix2

The optional resampling command below draws eight trajectories per hard training question from the stage-2 merge (seed 7). The launcher selects the grounded rounds and creates a union. For byte-identical replays, skip resampling and concatenate the released shards in filename order.

```bash
modal_run competition/modal_rest7.py --stage sample
modal_volume get halo-runs rest7-2026-12-13/sample "$REPRO/rest-sample"
PYTHONPATH=. python - <<'PY'
import os
from pathlib import Path
from competition.build_rft import (
    _cap_abstention_pairs, _tool_calls_of, build_balanced_mix, read_jsonl, write_jsonl,
)

root = Path(os.environ["REPRO"])
hard = Path(os.environ["HARD"])
sample = root / "rest-sample"
mix1 = root / "mix1"
mix1.mkdir(exist_ok=True)
pairs = zip(read_jsonl(sample / "train.jsonl"), read_jsonl(sample / "sft.jsonl"), strict=True)
pairs = [(row, trajectory) for row, trajectory in pairs if len(_tool_calls_of(trajectory["messages"])) == 2]
pairs = _cap_abstention_pairs(pairs, absent_items=383, train_items=1534)
write_jsonl(mix1 / "train.jsonl", (row for row, _ in pairs))
write_jsonl(mix1 / "sft.jsonl", (trajectory for _, trajectory in pairs))
build_balanced_mix(
    mix1, hard / "stage3/constructed.jsonl", hard / "train.jsonl", root / "mix2",
    absent_items=383, train_items=1534, max_non_direct_two_call=34, seed=7,
)
PY
```

The reference mix1 SFT SHA-256 is `cccb9a4e95cc7e442c65c5ce3858c13d02fc25089b741bf74cb1912e46073e18`. The 1,180-row mix2 combines 749 two-call and 431 constructed trajectories.

```bash
cat "$HARD"/stage3/rest7-mix2/sft-*.jsonl > "$REPRO/mix2.sft.jsonl"
printf '%s  %s\n' 0636d4580b854e5ba91a5e119a0691bde1183d513397acfe72a394d73db89e04 "$REPRO/mix2.sft.jsonl" | sha256sum --check
modal_volume put halo-runs "$REPRO/mix2.sft.jsonl" rest7-2026-12-13/mix2/sft.jsonl
modal_run competition/modal_rest7.py --stage train --mix mix2 \
  --sft-sha256 0636d4580b854e5ba91a5e119a0691bde1183d513397acfe72a394d73db89e04
```

Training reuses the stage-2 config and starts from checkpoint 150. Output is `checkpoints/rest7-2026-12-13-mix2/merged`. The mix2 source rows hash to `6fe69c0fd8a1a07b97bb2d87144b599643b2fda5c2a4be99a6eb58715628721f`. Its snapshot is identical to the root `train_pages.jsonl`.

### Stage 3c · LUFFY mixed-policy GRPO

Use the released 378 training questions and traces. The trace set contains 302 constructed trajectories and 76 corrected, grounded Nemotron teacher trajectories. The [branch notes](luffy8-mixed-grpo.md) describe selection and the trainer changes. The raw teacher run has failed episodes and reward values from a different scoring configuration. Use the verified trace corpus for training.

```bash
export LUFFY8_DATA="$HARD/stage3/luffy8"
cat "$LUFFY8_DATA"/{train,traces}.jsonl | sha256sum
modal_run competition/modal_luffy8.py --stage train --steps 16 --save-steps 8 \
  --data-sha256 1c1826b71f9f56f2ed77a328cde5c794769a8566a3cc32a94ff029f22fe1b10e
```

The launcher overrides the stage-1 config to use the stage-2 merge, hard training web, one off-policy member per group of eight when all policy rollouts score at most zero and a trace is available, learning rate `5e-7`, beta 0, and checkpoint saves at steps 8 and 16. The inherited training seed is 7. Use `luffy8-2026-12-13/train/checkpoint-8`.

### Stage 3d · GRPO4 from s6a

The [GRPO4 recipe](stage4-grpo.md#stage-4b-grpo-from-synth6-s6a-with-an-abstention-neutral-reward) uses seed 7, the stage-1 config with temperature 1.0, learning rate `5e-7`, beta `0.01`, and `abstention_penalty: 0.25`. The launcher starts from the s6a checkpoint and stops at the 32-minute deadline or if the reward or abstention guard trips.

```bash
export GRPO4_TRAIN="$HARD/stage3/grpo4/s6a-train.jsonl"
modal_run competition/modal_grpo4.py --stage train-s6a --steps 24 --save-steps 8 \
  --init /mnt/halo/synth6-2026-12-13/s6a/merged --abstention-penalty 0.25 --abstain-max 0.74 \
  --deadline-min 32 --train-sha256 288742fb30b94b4b37d7c5953b6db0f880c3e7bf3466134f234852183867e45a
```

Use `grpo4-2026-12-13/train-s6a/checkpoint-8` as the required fourth merge ingredient.

All training stages use Halo trainers. Environmental GRPO, LUFFY GRPO and GRPO on s6a use `whitehalo launch`, while RFT and the SFT branches invoke Halo’s SFT entrypoint directly. The tested merge module performs a weight-space post-step without a training loop.

## Stage 4 · TIES and evaluation

```bash
modal_run competition/modal_merge.py --stage merge --names ties-s6a45-g425-r7m215-l815,ties-s6a60-r7m220-l820
modal_run competition/modal_merge.py --stage gate --names ties-s6a45-g425-r7m215-l815 \
  --baseline ties-s6a60-r7m220-l820
```

[The merge launcher](modal_merge.py) anchors to checkpoint 150, trims task vectors to density 0.5, elects signs by weighted sum, and averages sign-aligned entries using weights 0.45 s6a, 0.25 GRPO4 checkpoint 8, 0.15 ReST mix2 and 0.15 LUFFY checkpoint 8. Scale is 1.0. It computes in FP32 and writes BF16 to `merge5-2026-12-13/ties-s6a45-g425-r7m215-l815`.

Alternatively, inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` with the checkout mounted, run the judge directly.

```bash
MODEL=$(hf download Aadir88/qwen3-4b-web-research-grpo --revision "$MODEL_REVISION")
EVAL_DATASET=Aadir88/halo-web-research-hard EVAL_REVISION="$DATASET_REVISION" \
  bash examples/grpo/environmental/web_research/run.sh judge-eval --seed 1 --seed 2 --seed 3 --fresh-seed 7 "$MODEL" g425
```

The published harness runs greedy at six turns. Generated seed 7 has 70 questions at SHA-256 `24ffe2944a3840f7fe1c1b879b6cb2385dacb64aa58ce76a3b370be7bd7fa853`. The held-out and fresh files are checked against [the pinned bundle manifest](../examples/grpo/environmental/web_research/hard-bundle.sha256). [Results, reproduction counts and limitations](SUBMISSION.md).

## Reference weight digests

Base weights are pinned to the following SHA-256s in the [Qwen snapshot](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554).

```text
75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6  model-00001-of-00003.safetensors
0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1  model-00002-of-00003.safetensors
7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d  model-00003-of-00003.safetensors
```

Reference SHA-256s for intermediate and final weights are relative to the Modal volume root.

```text
b2374e8a427161616eaa5460898b1b5cabd140d04d3bdb85ff6bbed582283266  checkpoints/main/checkpoint-150/model.safetensors
3154151132af1bcdd601a646afb80b59da54149acf0d16158b46c09e27209aca  checkpoints/rft-2026-12-11/merged/model-00001-of-00002.safetensors
1ecba241a9107c7323c07dd445eb7e7fe25cbc30f795cd38ba33d718e27c6341  checkpoints/rft-2026-12-11/merged/model-00002-of-00002.safetensors
b311b969dd2809ba5fcf5d557dd0d1c1d339117eec7040c0bb490b3d366d2fab  synth6-2026-12-13/s6a/merged/model-00001-of-00002.safetensors
89066617286c55f987098ab1168e53b7916036e2c8a0351844fe5bf5e387763c  synth6-2026-12-13/s6a/merged/model-00002-of-00002.safetensors
172bd021f185bf29923a3465f89efc3f80dea9035448403a777b4664ff3a1713  checkpoints/rest7-2026-12-13-mix2/merged/model-00001-of-00002.safetensors
5cf2581db8b85f76017f3c85290fdf737f0f7c3d1baf60ebd6f12be4485ddaab  checkpoints/rest7-2026-12-13-mix2/merged/model-00002-of-00002.safetensors
45c504113d4d327701a676aa9233e0be65eb6b72bfcb37096ecb50633e136bae  luffy8-2026-12-13/train/checkpoint-8/model.safetensors
b3b39f48120ce4a4439d2f0e222d0c13bd8e1409bbc300d77d29a0773afb6b79  grpo4-2026-12-13/train-s6a/checkpoint-8/model.safetensors
c995d246154e8dedab35495475b3946b8d273e2d181f09dd461c30d18c978bb7  merge5-2026-12-13/ties-s6a45-g425-r7m215-l815/model-00001-of-00002.safetensors
9d39d48fc5ed5c79a35f2249c5fc21be5698f23277aa191ab950e3887957d132  merge5-2026-12-13/ties-s6a45-g425-r7m215-l815/model-00002-of-00002.safetensors
```


## Switch the staged candidate

Update [merge-release.json](merge-release.json) with the selected candidate's measured counts and recipe. Refresh the model card, submission writeup, and manifest from the same data.

```bash
python competition/render_merge_release.py "$HOME/work/halo-or-fc/publish-stage/merge-g425-model/README.md"
```

After replacing the staged weights, regenerate the model SHA-256 manifest and compare against the selected candidate's Modal listing. The weight digests above document the staged g425 winner.
