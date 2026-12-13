"""Merge stage 2 with checkpoint 150 or the base model, then screen and gate the soups with greedy judge-eval."""

# ruff: noqa: T201
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal

WORKSPACE = Path("/workspace")
MOUNT = Path("/mnt/halo")
JUDGE = Path("/merge-judge")
RUN = MOUNT / "merge5-2026-12-13"
STAGE2 = MOUNT / "checkpoints/rft-2026-12-11/merged"
CHECKPOINT_150 = MOUNT / "checkpoints/main/checkpoint-150"
BASE = "Qwen/Qwen3-4B-Instruct-2507"
SOURCES = {
    "rft": STAGE2,
    "ckpt150": CHECKPOINT_150,
    "s6a": MOUNT / "synth6-2026-12-13/s6a/merged",
    "s6b": MOUNT / "synth6-2026-12-13/s6b/merged",
    "rest7-mix1": MOUNT / "checkpoints/rest7-2026-12-13-mix1/merged",
    "rest7-mix2": MOUNT / "checkpoints/rest7-2026-12-13-mix2/merged",
    "stage3": MOUNT / "checkpoints/stage3-2026-12-13/merged",
    "luffy8-c8": MOUNT / "luffy8-2026-12-13/train/checkpoint-8",
    "grpo4-s6a-c8": MOUNT / "grpo4-2026-12-13/train-s6a/checkpoint-8",
}
RECIPE = "examples/grpo/environmental/web_research/run.sh"
GPU_USD_PER_SECOND = 0.001192 + 8 * 0.0000131 + 32 * 0.00000222
CPU_USD_PER_SECOND = 4 * 0.0000131 + 48 * 0.00000222
CANDIDATES = {
    "lin-c150-a70": ("linear", {"rft": 0.7, "ckpt150": 0.3}, {}),
    "lin-c150-a50": ("linear", {"rft": 0.5, "ckpt150": 0.5}, {}),
    "wise-base-a85": ("linear", {"rft": 0.85, "base": 0.15}, {}),
    "ties-d50": ("ties", {"rft": 0.7, "ckpt150": 0.3}, {"density": 0.5, "scale": 1.0, "base": "base"}),
    "expo-c150-a125": ("linear", {"rft": 1.25, "ckpt150": -0.25}, {}),
    "lin-s6a-a50": ("linear", {"rft": 0.5, "s6a": 0.5}, {}),
    "ties-s6a-a50": ("ties", {"rft": 0.5, "s6a": 0.5}, {"density": 0.5, "scale": 1.0, "base": "ckpt150"}),
    "lin-rest7m2-a50": ("linear", {"rft": 0.5, "rest7-mix2": 0.5}, {}),
    "ties-rest7m2-a50": ("ties", {"rft": 0.5, "rest7-mix2": 0.5}, {"density": 0.5, "scale": 1.0, "base": "ckpt150"}),
    "ties-s6a-r7m2": ("ties", {"rft": 0.4, "s6a": 0.3, "rest7-mix2": 0.3}, {"density": 0.5, "scale": 1.0, "base": "ckpt150"}),
    "ties-s6a-r7m2-l8": (
        "ties",
        {"rft": 0.35, "s6a": 0.25, "rest7-mix2": 0.25, "luffy8-c8": 0.15},
        {"density": 0.5, "scale": 1.0, "base": "ckpt150"},
    ),
    "ties-s6a-r7m2-st3": (
        "ties",
        {"rft": 0.3, "s6a": 0.25, "rest7-mix2": 0.25, "stage3": 0.2},
        {"density": 0.5, "scale": 1.0, "base": "ckpt150"},
    ),
    "ties-s6a75-l825": (
        "ties",
        {"s6a": 0.75, "luffy8-c8": 0.25},
        {"density": 0.5, "scale": 1.0, "base": "ckpt150"},
    ),
    "ties-s6a60-r7m220-l820": (
        "ties",
        {"s6a": 0.6, "rest7-mix2": 0.2, "luffy8-c8": 0.2},
        {"density": 0.5, "scale": 1.0, "base": "ckpt150"},
    ),
    "wise-s6a-g4s6a-a50": ("linear", {"s6a": 0.5, "grpo4-s6a-c8": 0.5}, {}),
    "wise-s6a-g4s6a-a30": ("linear", {"s6a": 0.7, "grpo4-s6a-c8": 0.3}, {}),
    "ties-s6a45-g425-r7m215-l815": (
        "ties",
        {"s6a": 0.45, "grpo4-s6a-c8": 0.25, "rest7-mix2": 0.15, "luffy8-c8": 0.15},
        {"density": 0.5, "scale": 1.0, "base": "ckpt150"},
    ),
}
TIMEOUTS = {"merge": 40 * 60, "smoke": 20 * 60, "screen": 60 * 60, "gate": 45 * 60}

app = modal.App("halo-merge5-2026-12-13")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({"PYTHONPATH": str(WORKSPACE)})
)
if modal.is_local():
    root = Path(__file__).resolve().parents[1]
    bundle = Path(os.environ.get("JUDGE_DATASET_DIR", root.parent / "halo-submit-data/hf-dataset")).resolve()
    image = image.add_local_dir(
        root,
        str(WORKSPACE),
        ignore=[".git", ".agents", ".claude", "data", "checkpoints", "**/.env*", "**/.*_cache", "**/__pycache__"],
    ).add_local_dir(bundle, str(JUDGE))

with image.imports():
    from huggingface_hub import snapshot_download

    from competition.merge_soup import merge_checkpoints


@app.function(image=image, cpu=4, memory=48 * 1024, volumes={str(MOUNT): volume}, timeout=TIMEOUTS["merge"])
def merge(name: str) -> None:
    started = time.monotonic()
    method, weights, options = CANDIDATES[name]
    used_keys = list(dict.fromkeys([*weights, *([options["base"]] if options.get("base") else [])]))
    sources = dict(SOURCES)
    if "base" in used_keys:
        base = snapshot_download(BASE, cache_dir=str(MOUNT / "hf/hub"), allow_patterns=["*.json", "*.safetensors"])
        sources["base"] = Path(base)
    used = {key: sources[key] for key in used_keys}
    try:
        merge_checkpoints(RUN / name, used, method, weights, **options)
    finally:
        volume.commit()
        elapsed = time.monotonic() - started
        print(f"merge {name} took {elapsed:.1f}s, estimated compute ${elapsed * CPU_USD_PER_SECOND:.2f}", flush=True)


def run(command: list[str], **env: str) -> None:
    print(f"Running {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": str(WORKSPACE), **env}, check=True)


@app.function(image=image, gpu="H100!", cpu=8, memory=32768, volumes={str(MOUNT): volume}, timeout=TIMEOUTS["screen"])
def judge(stage: str, labels: list[str], seeds: list[int], fresh_seed: int, examples: int) -> None:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"], text=True)
    if len(gpu.splitlines()) != 1 or not gpu.startswith("NVIDIA H100 "):
        raise RuntimeError(f"Expected one H100, got {gpu}")
    started = time.monotonic()
    output = RUN / stage
    output.mkdir(parents=True, exist_ok=False)
    flags = [arg for seed in seeds for arg in ("--seed", str(seed))]
    flags += ["--fresh-seed", str(fresh_seed)] if fresh_seed else []
    try:
        with tempfile.TemporaryDirectory(prefix="halo-merge5-judge-") as tmp:
            data = Path(tmp) / "hard"
            shutil.copytree(JUDGE, data)
            for label in labels:
                model = STAGE2 if label == "stage2" else RUN / label
                if not (model / "config.json").is_file():
                    raise FileNotFoundError(f"Expected a complete Hugging Face checkpoint at {model}")
                artifacts = output / label
                artifacts.mkdir()
                (data / "eval").symlink_to(artifacts, target_is_directory=True)
                model_started = time.monotonic()
                run(
                    ["bash", RECIPE, "judge-eval", *flags, str(model), label],
                    WEB_RESEARCH_HARD=str(data),
                    EVAL_ARGS="--temperature 0",
                    EVAL_EXAMPLES=str(examples),
                    HF_HOME=str(MOUNT / "hf"),
                )
                print(f"{label} judge command took {time.monotonic() - model_started:.1f}s", flush=True)
                if fresh_seed:
                    shutil.copy2(
                        data / f"gen-s{fresh_seed}/contamination.jsonl", artifacts / "generated-contamination.jsonl"
                    )
                (data / "eval").unlink()
                volume.commit()
    finally:
        volume.commit()
        elapsed = time.monotonic() - started
        print(f"{stage} took {elapsed:.1f}s, estimated compute ${elapsed * GPU_USD_PER_SECOND:.2f}", flush=True)


@app.local_entrypoint()
def main(stage: str, names: str = "", stage_dir: str = "", fresh_seed: int = 0, baseline: str = "stage2") -> None:
    chosen = names.split(",") if names else list(CANDIDATES)
    print(f"{stage} {chosen}", flush=True)
    if stage == "merge":
        print(f"merge ceiling ${len(chosen) * TIMEOUTS['merge'] * CPU_USD_PER_SECOND:.2f}", flush=True)
        list(merge.map(chosen))
        return
    if stage == "gate" and len(chosen) != 1:
        raise ValueError("Gate exactly one candidate against stage 2")
    timeout = TIMEOUTS[stage]
    print(f"{stage} timeout ceiling ${timeout * GPU_USD_PER_SECOND:.2f}", flush=True)
    if stage == "smoke":
        judge.with_options(timeout=timeout).remote(stage_dir or "smoke", chosen[:1], [1], fresh_seed, 8)
    elif stage == "screen":
        judge.with_options(timeout=timeout).remote(stage_dir or "screen", chosen, [1], fresh_seed, 0)
    elif stage == "gate":
        judge.with_options(timeout=timeout).remote(stage_dir or f"gate-{chosen[0]}", [baseline, *chosen], [1, 2, 3], 7, 0)
    else:
        raise ValueError(f"Unknown stage {stage}")
