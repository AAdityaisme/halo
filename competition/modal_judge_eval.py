"""Run the judge command on one H100 against a staged copy of the pinned dataset.

From the checkout root, with Modal credentials in the environment:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 \
      uv run --no-project --with 'modal>=1.7' --with pyyaml modal run --detach competition/modal_judge_eval.py

Set JUDGE_DATASET_DIR to the local bundle if it lives outside ../halo-submit-data/hf-dataset.
The runner copies it to a writable WEB_RESEARCH_HARD directory for judge-eval.
Pass --eval-args to replay a manifest's EVAL_ARGS, or --timeout-minutes to lower the spending ceiling.
Artifacts are written to judge-eval/<run-id> on the halo-runs Volume.
"""

# ruff: noqa: T201
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import modal

WORKSPACE = Path("/workspace")
MOUNT = Path("/mnt/halo")
DATASET = Path("/judge-data")
TIMEOUT = 2 * 3600
CPUS = 8
MEMORY_GIB = 32
USD_PER_SECOND = 0.001192 + CPUS * 0.0000131 + MEMORY_GIB * 0.00000222
MODELS = {
    "base": "Qwen/Qwen3-4B-Instruct-2507",
    "main": str(MOUNT / "checkpoints/main/checkpoint-150"),
}

app = modal.App("halo-judge-eval")
volume = modal.Volume.from_name("halo-runs", version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([])
if modal.is_local():
    checkout = Path(__file__).resolve().parents[1]
    bundle = Path(os.environ.get("JUDGE_DATASET_DIR", checkout.parent / "halo-submit-data/hf-dataset")).resolve()
    image = image.add_local_dir(
        checkout,
        str(WORKSPACE),
        ignore=[".git", ".agents", ".claude", "data", "checkpoints", "**/.env*", "**/.*_cache", "**/__pycache__"],
    ).add_local_dir(bundle, str(DATASET))


@app.function(
    image=image, gpu="H100!", cpu=CPUS, memory=MEMORY_GIB * 1024, volumes={str(MOUNT): volume}, timeout=TIMEOUT
)
def judge_eval(run_id: str, models: list[str], eval_args: str) -> None:
    started = time.monotonic()
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.free", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(gpus) != 1 or not gpus[0].startswith("NVIDIA H100 "):
        raise RuntimeError(f"Expected one H100, got {gpus}")
    print(f"GPU, driver, free memory: {gpus[0]}", flush=True)
    output = MOUNT / "judge-eval" / run_id
    try:
        with tempfile.TemporaryDirectory(prefix="halo-judge-") as tmp:
            data = Path(tmp) / "hard"
            shutil.copytree(DATASET, data)
            env = {**os.environ, "WEB_RESEARCH_HARD": str(data), "EVAL_ARGS": eval_args}
            print(f"Dataset staging took {time.monotonic() - started:.2f}s", flush=True)
            for name in models:
                model = MODELS[name]
                if name == "main" and not (Path(model) / "config.json").is_file():
                    raise FileNotFoundError(f"Expected a complete Hugging Face checkpoint at {model}")
                artifacts = output / name
                artifacts.mkdir(parents=True)
                (data / "eval").symlink_to(artifacts, target_is_directory=True)
                command = [
                    "bash",
                    "examples/grpo/environmental/web_research/run.sh",
                    "judge-eval",
                    "--seed",
                    "1",
                    "--seed",
                    "2",
                    "--seed",
                    "3",
                    "--fresh-seed",
                    "7",
                    model,
                ]
                print(f"Running {' '.join(command)}", flush=True)
                model_started = time.monotonic()
                try:
                    subprocess.run(command, cwd=WORKSPACE, env=env, check=True)
                finally:
                    print(f"{name} command took {time.monotonic() - model_started:.2f}s", flush=True)
                    (data / "eval").unlink()
                    contamination = data / "gen-s7/contamination.jsonl"
                    if contamination.is_file():
                        shutil.copy2(contamination, artifacts / "generated-contamination.jsonl")
                    volume.commit()
    finally:
        elapsed = time.monotonic() - started
        print(f"Function ran for {elapsed:.2f}s, estimated compute ${elapsed * USD_PER_SECOND:.2f}", flush=True)


@app.local_entrypoint()
def main(only: str = "", eval_args: str = "", timeout_minutes: int = TIMEOUT // 60) -> None:
    if only and only not in MODELS:
        raise ValueError("--only must be base or main")
    if not 0 < timeout_minutes <= TIMEOUT // 60:
        raise ValueError(f"--timeout-minutes must be between 1 and {TIMEOUT // 60}")
    models = [only] if only else list(MODELS)
    timeout = timeout_minutes * 60
    estimate = min(timeout, (12 + len(models) * 25) * 60) * USD_PER_SECOND
    run_id = uuid4().hex[:12]
    print(f"Estimated compute ${estimate:.2f} (timeout ceiling ${timeout * USD_PER_SECOND:.2f})", flush=True)
    print(f"Artifacts on halo-runs at judge-eval/{run_id}", flush=True)
    judge_eval.with_options(timeout=timeout).remote(run_id, models, eval_args)
