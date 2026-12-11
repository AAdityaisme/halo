# Stage 2 rejection-sampling fine-tuning

Stage 2 starts from `halo-runs:checkpoints/main/checkpoint-150`, produced by [stage 1](stage1-grpo.yaml). It uses the hard training rows and their frozen snapshot from the bundle checked against `examples/grpo/environmental/web_research/hard-bundle.sha256`.

## Sample and select

Run from the checkout root with Modal credentials in the environment and `JUDGE_DATASET_DIR` pointing to the verified hard bundle.

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach competition/modal_rft.py --stage smoke
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach competition/modal_rft.py --stage sample
```

The sampler uses seed 7, temperature 1.0, top-p 0.95 and eight draws per training question. It uses the judge prompt, six-turn cap, frozen-web tools and environment reward. The selector ranks eligible draws by reward and uses the earliest draw to break ties. Answerable rows require a correct, supported answer with every citation grounded. Correct abstentions are eligible only on absent-gold rows, with any cited pages read. The retained abstentions are capped at the hard training split's absent share.

The full run generated 12,272 rollouts and selected 895, including 188 abstentions (21.0%, against a 25.0% cap). The selected set's SHA-256 is `5388873dd3a24b1d78bd9272cb6e177bf6752fc93805cc9ac087210950518c9f`.

## Audit and train

From the checkout root, download the selected data and source rows. Use the public Halo hopper 1.3.1 image for the audit.

```bash
RFT_DATA=$(mktemp -d)
uvx --from 'modal==1.7.0' modal volume get halo-runs rft-2026-12-11/sample/train.jsonl "$RFT_DATA/train.jsonl"
uvx --from 'modal==1.7.0' modal volume get halo-runs rft-2026-12-11/sample/sft.jsonl "$RFT_DATA/sft.jsonl"
cp "$JUDGE_DATASET_DIR/train_pages.jsonl" "$RFT_DATA/train_pages.jsonl"

docker run --rm --memory=6g --cpus=2 --network=none \
  -v "$PWD:/workspace:ro" -v "$JUDGE_DATASET_DIR:/bundle:ro" -v "$RFT_DATA:/rft" \
  -w /workspace -e PYTHONPATH=/workspace --entrypoint bash \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 -ec '
    mkdir /tmp/hard
    cp -as /bundle/. /tmp/hard/
    WEB_RESEARCH_HARD=/tmp/hard GEN_WORKERS=2 bash examples/grpo/environmental/web_research/run.sh hard-gen 7
    python scripts/before_training/check_hard_web_qa_overlap.py --data /rft \
      --eval /bundle/test.jsonl /bundle/fresh/test.jsonl /tmp/hard/gen-s7/test.jsonl --fail_on_overlap
  '

SFT_SHA256=$(sha256sum "$RFT_DATA/sft.jsonl" | cut -d ' ' -f 1)
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach \
  competition/modal_rft.py --stage train --sft-sha256 "$SFT_SHA256"
```

The audit matched each SFT prompt to a selected hard-train row and checked those rows and the 1,962 training pages. It found zero contaminated items among 300 held-out, 300 fresh and 70 generated questions. The generated set uses seed 7 and is used only in the audit and evaluation.

[Halo SFT](../scripts/training/sft.py) trains the [stage-2 config](stage2-rft.yaml) for two epochs using seed 7, rank-64 LoRA and a peak learning rate of `2e-5`. The launcher checks the SFT digest before training and uses Halo's streaming adapter merge to produce `halo-runs:checkpoints/rft-2026-12-11/merged`. The two-step SFT smoke used the selected smoke traces, with `--stage smoke-train` and their SFT digest.

## Evaluate

```bash
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach \
  competition/modal_rft.py --stage judge
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach \
  competition/modal_rft.py --stage paired-judge
```

The paired run evaluates the base model and the merged candidate on one H100 in the same Modal job. Both use greedy `judge-eval` for seeds 1, 2 and 3, with `--fresh-seed 7`. The separate general-capability run used the fixed IFEval, MMLU-Pro, GSM8K and BFCL samples from the general-check worktree.

From the general-check checkout at `10bd861`, the same launcher can pin an exact H100 for the paired general test.

```bash
uv run --no-project --with 'modal==1.7.0' --with pyyaml python - <<'PY'
import modal
from examples.grpo.environmental.web_research.modal import launch

with modal.enable_output(), launch.app.run(detach=True):
    print(launch.general.with_options(gpu="H100!").remote("rft-2026-12-11/merged", 30 * 60))
PY
```

## Gate

Stage 2 was adopted only after it beat checkpoint 150 on both hard splits by at least 3 points. Every seed also had to land above checkpoint 150's mean, `not stated` accuracy could not drop, and general capability had to stay within the base model's 95% intervals. Grounded correct answers per greedy seed (1, 2, 3):

| Split | Base | Checkpoint 150 | Stage 2 |
|---|---|---|---|
| Held-out (300) | 89, 89, 89 | 157, 157, 157 | 178, 181, 178 |
| Fresh (300) | 131, 129, 132 | 195, 193, 193 | 219, 219, 219 |
| Generated seed 7 (70) | 24, 24, 24 | 35, 34, 35 | 44, 45, 45 |

Base and stage-2 counts come from the paired job; the checkpoint-150 counts come from the stage-1 greedy run. Correct `not stated` answers on the 66 absent-gold questions rose from 20 to 39–42 on held-out and from 36–37 to 62 on fresh.
