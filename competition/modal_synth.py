"""Train and evaluate the synth6 mixes (stage-2 RFT rows plus constructed trajectories) with Halo SFT on one H100."""

# ruff: noqa: T201
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal
from yaml import safe_dump, safe_load

WORKSPACE = Path("/workspace")
MOUNT = Path("/mnt/halo")
JUDGE = Path("/rft-judge")
STAGE2 = MOUNT / "checkpoints/rft-2026-12-11/merged"
RUN = MOUNT / "synth6-2026-12-13"
RECIPE = "examples/grpo/environmental/web_research/run.sh"
USD_PER_SECOND = 0.001192 + 8 * 0.0000131 + 32 * 0.00000222
TIMEOUTS = {"smoke-train": 20 * 60, "train": 120 * 60, "screen": 20 * 60, "paired-judge": 50 * 60, "sample": 45 * 60}

app = modal.App("halo-synth6-2026-12-13")
volume = modal.Volume.from_name("halo-runs", version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([])
if modal.is_local():
    root = Path(__file__).resolve().parents[1]
    bundle = Path(os.environ.get("JUDGE_DATASET_DIR", root.parent / "halo-submit-data/hf-dataset")).resolve()
    image = image.add_local_dir(
        root,
        str(WORKSPACE),
        ignore=[".git", ".agents", ".claude", "data", "checkpoints", "**/.env*", "**/.*_cache", "**/__pycache__"],
    )
    judge_image = image.add_local_dir(bundle, str(JUDGE))


def verify_gpu() -> None:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], text=True)
    if len(gpu.splitlines()) != 1 or not gpu.startswith("NVIDIA H100 "):
        raise RuntimeError(f"Expected one H100, got {gpu}")
    print(gpu.strip(), flush=True)
    subprocess.run(["df", "-h", str(MOUNT), "/tmp"], check=True)


def record(mix: str, stage: str, ok: bool, started: float) -> None:
    elapsed = time.monotonic() - started
    status = RUN / mix / f"{stage}.status"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(f"{'ok' if ok else 'failed'} {elapsed:.1f}s ${elapsed * USD_PER_SECOND:.2f}\n")
    print(f"{stage} {mix} {status.read_text().strip()}", flush=True)


def run(command: list[str], **env: str) -> None:
    print(f"Running {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": str(WORKSPACE), **env}, check=True)


def train(stage: str, mix: str, sft_sha256: str) -> None:
    smoke = stage == "smoke-train"
    sft_rows = RUN / "data" / f"{mix}.jsonl"
    if hashlib.sha256(sft_rows.read_bytes()).hexdigest() != sft_sha256:
        raise ValueError("Training data digest differs from the verified SFT set")
    target = RUN / ("smoke-train" if smoke else mix)
    target.mkdir(parents=True, exist_ok=False)
    config = safe_load((WORKSPACE / "competition/synth6.yaml").read_text())
    config.update(dataset=str(sft_rows), output_dir=str(target / "adapter"))
    if smoke:
        config.update(max_steps=2, gradient_accumulation_steps=1, warmup_steps=0, save_strategy="steps", save_steps=2)
    config_path = target / "recipe.yaml"
    config_path.write_text(safe_dump(config, sort_keys=False))
    run(
        ["python", "scripts/training/sft.py", str(config_path)],
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        HF_HOME=str(MOUNT / "hf"),
    )
    adapters = list((target / "adapter").glob("checkpoint-*/adapter_config.json"))
    if len(adapters) != 1:
        raise ValueError(f"Expected one final LoRA adapter under {target}: {adapters}")
    run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapters[0].parent),
            "--output_dir",
            str(target / "merged"),
            "--streaming",
        ]
    )
    if not (target / "merged/config.json").is_file():
        raise ValueError("The merged model has no config.json")


@app.function(image=image, gpu="H100!", cpu=8, memory=32768, volumes={str(MOUNT): volume}, timeout=TIMEOUTS["train"])
def fit(stage: str, mix: str, sft_sha256: str) -> None:
    verify_gpu()
    started = time.monotonic()
    ok = False
    try:
        train(stage, mix, sft_sha256)
        ok = True
    finally:
        record(mix, stage, ok, started)
        volume.commit()


@app.function(
    image=judge_image if modal.is_local() else image,
    gpu="H100!",
    cpu=8,
    memory=32768,
    volumes={str(MOUNT): volume},
    timeout=TIMEOUTS["paired-judge"],
)
def judge(stage: str, mix: str, reference: str = "") -> None:
    """``screen``: the candidate on held-out and fresh, seed 1. ``paired-judge``: stage 2 and the candidate, seeds 1-3 with
    the fresh and generated sets, in one job on one GPU."""
    verify_gpu()
    started = time.monotonic()
    output = RUN / mix / (f"{stage}-vs-{reference}" if reference else stage)
    output.mkdir(parents=True, exist_ok=False)
    ok = False
    candidate = str(RUN / mix / "merged")
    paired = stage == "paired-judge"
    baseline = str(RUN / reference / "merged") if reference else str(STAGE2)
    models = [("rft", baseline), ("cand", candidate)] if paired else [("cand", candidate)]
    seeds = ["--seed", "1", "--seed", "2", "--seed", "3", "--fresh-seed", "7"] if paired else ["--seed", "1"]
    try:
        with tempfile.TemporaryDirectory(prefix="halo-synth6-judge-") as tmp:
            data = Path(tmp) / "hard"
            shutil.copytree(JUDGE, data)
            for label, model in models:
                artifacts = output / label
                artifacts.mkdir()
                (data / "eval").symlink_to(artifacts, target_is_directory=True)
                model_started = time.monotonic()
                run(
                    ["bash", RECIPE, "judge-eval", *seeds, model, label],
                    WEB_RESEARCH_HARD=str(data),
                    EVAL_ARGS="--temperature 0",
                    HF_HOME=str(MOUNT / "hf"),
                )
                print(f"{label} judge command took {time.monotonic() - model_started:.1f}s", flush=True)
                if paired:
                    shutil.copy2(data / "gen-s7/contamination.jsonl", artifacts / "generated-contamination.jsonl")
                (data / "eval").unlink()
        ok = True
    finally:
        record(mix, f"{stage}-vs-{reference}" if reference else stage, ok, started)
        volume.commit()


@app.function(
    image=judge_image if modal.is_local() else image,
    gpu="H100!",
    cpu=8,
    memory=32768,
    volumes={str(MOUNT): volume},
    timeout=TIMEOUTS["sample"],
)
def sample(mix: str) -> None:
    """Eight draws per hard training question from ``mix``'s merged model, with stage 2's sampler settings."""
    verify_gpu()
    started = time.monotonic()
    pinned = WORKSPACE / Path(RECIPE).with_name("hard-bundle.sha256")
    sums = [line for line in pinned.read_text().splitlines() if line.split()[-1] in {"train.jsonl", "train_pages.jsonl"}]
    if len(sums) != 2:
        raise ValueError("Expected two pinned hard training inputs")
    subprocess.run(["sha256sum", "--check"], cwd=JUDGE, input="\n".join(sums) + "\n", text=True, check=True)
    out = RUN / mix / "sample"
    out.mkdir(parents=True, exist_ok=False)
    ok = False
    try:
        shutil.copy2(JUDGE / "train_pages.jsonl", out / "train_pages.jsonl")
        run(["bash", RECIPE, "rft-sample", str(RUN / mix / "merged"), str(JUDGE / "train.jsonl")], WEB_RESEARCH_DATA=str(out))
        ok = True
    finally:
        record(mix, "sample", ok, started)
        volume.commit()


@app.local_entrypoint()
def main(stage: str, mix: str, sft_sha256: str = "", reference: str = "") -> None:
    timeout = TIMEOUTS[stage]
    print(f"{stage} {mix} timeout ceiling ${timeout * USD_PER_SECOND:.2f}", flush=True)
    if stage == "sample":
        sample.with_options(timeout=timeout).spawn(mix)
    elif stage in ("smoke-train", "train"):
        if len(sft_sha256) != 64:
            raise ValueError("Supply the verified SFT data SHA-256")
        fit.with_options(timeout=timeout).spawn(stage, mix, sft_sha256)
    else:
        judge.with_options(timeout=timeout).spawn(stage, mix, reference)
