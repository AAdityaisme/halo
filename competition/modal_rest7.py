"""Run the hard-train rejection sampling and Halo SFT on one exact H100."""

# ruff: noqa: T201
import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal
from yaml import safe_dump, safe_load

WORKSPACE = Path("/workspace")
MOUNT = Path("/mnt/halo")
TRAIN = Path("/rft-train")
JUDGE = Path("/rft-judge")
MODEL = MOUNT / "checkpoints/main/checkpoint-150"
SAMPLE_MODEL = MOUNT / "checkpoints/rft-2026-12-11/merged"
STAGE2_SAMPLE = MOUNT / "rft-2026-12-11/sample"
RUN = MOUNT / "rest7-2026-12-13"
CHECKPOINT = MOUNT / "checkpoints/rest7-2026-12-13"
RECIPE = "examples/grpo/environmental/web_research/run.sh"
USD_PER_SECOND = 0.001192 + 8 * 0.0000131 + 32 * 0.00000222
TIMEOUTS = {
    "smoke": 20 * 60,
    "sample": 105 * 60,
    "smoke-train": 20 * 60,
    "train": 120 * 60,
    "screen": 20 * 60,
    "judge": 30 * 60,
    "paired-judge": 45 * 60,
}

app = modal.App("halo-rest7-2026-12-13")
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
    train_image = image
    for filename in ("train.jsonl", "train_pages.jsonl"):
        train_image = train_image.add_local_file(bundle / filename, str(TRAIN / filename))


def verify_gpu() -> None:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], text=True)
    if len(gpu.splitlines()) != 1 or not gpu.startswith("NVIDIA H100 "):
        raise RuntimeError(f"Expected one H100, got {gpu}")
    print(gpu.strip(), flush=True)
    subprocess.run(["df", "-h", str(MOUNT), "/tmp"], check=True)


def run(command: list[str], **env: str) -> None:
    print(f"Running {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": str(WORKSPACE), **env}, check=True)


def sample(stage: str, out: Path) -> None:
    pinned = WORKSPACE / Path(RECIPE).with_name("hard-bundle.sha256")
    sums = [
        line for line in pinned.read_text().splitlines() if line.split()[-1] in {"train.jsonl", "train_pages.jsonl"}
    ]
    if len(sums) != 2:
        raise ValueError("Expected two pinned hard training inputs")
    subprocess.run(["sha256sum", "--check"], cwd=TRAIN, input="\n".join(sums) + "\n", text=True, check=True)
    shutil.copy2(TRAIN / "train_pages.jsonl", out / "train_pages.jsonl")
    rows = TRAIN / "train.jsonl"
    if stage == "smoke":
        data = [json.loads(line) for line in rows.read_text().splitlines()]
        absent = [row for row in data if row["answer"] == "not stated"]
        answerable = [row for row in data if row["answer"] != "not stated"]
        rng = random.Random(7)
        rows = out / "smoke.jsonl"
        rows.write_text("".join(json.dumps(row) + "\n" for row in rng.sample(absent, 6) + rng.sample(answerable, 18)))
    run(["bash", RECIPE, "rft-sample", str(SAMPLE_MODEL), str(rows)], WEB_RESEARCH_DATA=str(out))
    build_cmd = [
        "python",
        "competition/build_rft.py",
        str(TRAIN / "train.jsonl"),
        str(rows),
        str(out / "eval/rft-train-s7.jsonl"),
        str(out),
        "--prefer-diverse-tools",
    ]
    if stage == "sample":
        build_cmd += ["--union", str(STAGE2_SAMPLE)]
    run(build_cmd)


@app.function(
    image=train_image if modal.is_local() else image,
    gpu="H100!",
    cpu=8,
    memory=32768,
    volumes={str(MOUNT): volume},
    timeout=TIMEOUTS["sample"],
)
def collect(stage: str) -> None:
    verify_gpu()
    started = time.monotonic()
    out = RUN / stage
    out.mkdir(parents=True, exist_ok=False)
    try:
        sample(stage, out)
    finally:
        volume.commit()
        elapsed = time.monotonic() - started
        print(f"{stage} took {elapsed:.1f}s, estimated compute ${elapsed * USD_PER_SECOND:.2f}", flush=True)


def _checkpoint_dir(mix: str) -> Path:
    return CHECKPOINT if mix == "sample" else MOUNT / f"checkpoints/rest7-2026-12-13-{mix}"


def _run_dir(mix: str) -> Path:
    return RUN if mix == "sample" else RUN / mix


def train(stage: str, sft_sha256: str, mix: str = "sample") -> None:

    smoke = stage == "smoke-train"
    sft_rows = RUN / ("smoke" if smoke else mix) / "sft.jsonl"
    if hashlib.sha256(sft_rows.read_bytes()).hexdigest() != sft_sha256:
        raise ValueError("Training data digest differs from the verified SFT set")
    target = RUN / stage if smoke else _checkpoint_dir(mix)
    target.mkdir(parents=True, exist_ok=False)
    config = safe_load((WORKSPACE / "competition/stage2-rft.yaml").read_text())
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
def fit(stage: str, sft_sha256: str, mix: str = "sample") -> None:
    verify_gpu()
    started = time.monotonic()
    try:
        train(stage, sft_sha256, mix)
    finally:
        volume.commit()
        elapsed = time.monotonic() - started
        print(f"{stage} ({mix}) took {elapsed:.1f}s, estimated compute ${elapsed * USD_PER_SECOND:.2f}", flush=True)


@app.function(
    image=judge_image if modal.is_local() else image,
    gpu="H100!",
    cpu=8,
    memory=32768,
    volumes={str(MOUNT): volume},
    timeout=TIMEOUTS["judge"],
)
def judge(stage: str, mix: str = "sample") -> None:
    verify_gpu()
    started = time.monotonic()
    output = _run_dir(mix) / stage
    output.mkdir(parents=True, exist_ok=False)
    candidate = str(_checkpoint_dir(mix) / "merged")
    paired = stage == "paired-judge"
    screen = stage == "screen"
    models = [("stage2", str(SAMPLE_MODEL)), ("rest7", candidate)] if paired else [("rest7", candidate)]
    seed_args = ["--seed", "1"] if screen else ["--seed", "1", "--seed", "2", "--seed", "3", "--fresh-seed", "7"]
    try:
        with tempfile.TemporaryDirectory(prefix="halo-rft-judge-") as tmp:
            data = Path(tmp) / "hard"
            shutil.copytree(JUDGE, data)
            for label, model in models:
                artifacts = output / label if paired else output
                artifacts.mkdir(exist_ok=True)
                (data / "eval").symlink_to(artifacts, target_is_directory=True)
                model_started = time.monotonic()
                run(
                    ["bash", RECIPE, "judge-eval", *seed_args, model, label],
                    WEB_RESEARCH_HARD=str(data),
                    EVAL_ARGS="--temperature 0",
                    HF_HOME=str(MOUNT / "hf"),
                )
                print(f"{label} judge command took {time.monotonic() - model_started:.1f}s", flush=True)
                if not screen:
                    shutil.copy2(data / "gen-s7/contamination.jsonl", artifacts / "generated-contamination.jsonl")
                (data / "eval").unlink()
    finally:
        volume.commit()
        elapsed = time.monotonic() - started
        print(f"{stage} ({mix}) took {elapsed:.1f}s, estimated compute ${elapsed * USD_PER_SECOND:.2f}", flush=True)


@app.local_entrypoint()
def main(stage: str, sft_sha256: str = "", mix: str = "sample") -> None:
    timeout = TIMEOUTS[stage]
    print(f"{stage} ({mix}) timeout ceiling ${timeout * USD_PER_SECOND:.2f}", flush=True)
    if stage in ("smoke", "sample"):
        collect.with_options(timeout=timeout).remote(stage)
    elif stage in ("smoke-train", "train"):
        if len(sft_sha256) != 64:
            raise ValueError("Supply the verified SFT data SHA-256")
        fit.with_options(timeout=timeout).remote(stage, sft_sha256, mix)
    else:
        judge.with_options(timeout=timeout).remote(stage, mix)
