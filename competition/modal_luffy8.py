"""LUFFY-style mixed-policy GRPO in the web-research environment, starting from the stage-2 RFT weights.

``build_luffy8.py`` writes the off-policy traces and their training rows; ``smoke``/``train`` run Halo's environmental
GRPO on two H100s the way stage 1 did (launch.py's image and server) with ``off_policy_traces`` set, so a group whose
on-policy draws all fail trains on the trace as its eighth member; ``screen`` and ``gate`` score checkpoints with the
stage-2 gate's greedy judge-eval.
"""

# ruff: noqa: T201
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from yaml import safe_dump, safe_load

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/workspace")
sys.path.insert(0, str(ROOT / "examples/grpo/environmental/web_research/modal"))
import launch  # noqa: E402

WORKSPACE = Path("/workspace")
MOUNT = Path("/mnt/halo")
LANE = MOUNT / "luffy8-2026-12-13"
BUNDLE = Path("/luffy8-bundle")
DATA = WORKSPACE / "data/luffy8"
INIT = MOUNT / "checkpoints/rft-2026-12-11/merged"
RECIPE = "examples/grpo/environmental/web_research/run.sh"
H100_USD_PER_S = 0.001192 + 8 * 0.0000131 + 32 * 0.00000222

app = modal.App("halo-luffy8-2026-12-13")
volume = launch.volume
eval_image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1").entrypoint([])
grpo_image = launch.image
if modal.is_local():
    bundle = Path(os.environ.get("JUDGE_DATASET_DIR", ROOT.parent / "halo-submit-data/hf-dataset")).resolve()
    eval_image = eval_image.add_local_dir(
        ROOT,
        str(WORKSPACE),
        ignore=[".git", ".agents", ".claude", "data", "checkpoints", "**/.env*", "**/.*_cache", "**/__pycache__"],
    ).add_local_dir(bundle, str(BUNDLE))
    lane_data = Path(os.environ.get("LUFFY8_DATA", Path.home() / "work/halo-or-fc/runs/luffy8-2026-12-13/data"))
    if (lane_data / "traces.jsonl").is_file():
        grpo_image = (
            grpo_image.add_local_file(lane_data / "train.jsonl", str(DATA / "train.jsonl"))
            .add_local_file(lane_data / "traces.jsonl", str(DATA / "traces.jsonl"))
            .add_local_file(bundle / "train_pages.jsonl", str(DATA / "train_pages.jsonl"))
        )


def verify_bundle(names: set[str], where: Path) -> None:
    pinned = (WORKSPACE / Path(RECIPE).with_name("hard-bundle.sha256")).read_text().splitlines()
    sums = [line for line in pinned if line.split()[-1] in names]
    if len(sums) != len(names):
        raise ValueError(f"Expected {len(names)} pinned inputs, got {sums}")
    subprocess.run(["sha256sum", "--check"], cwd=where, input="\n".join(sums) + "\n", text=True, check=True)


def data_digest(where: Path) -> str:
    """One SHA-256 over the training rows and the off-policy traces, in that order."""
    return hashlib.sha256(
        b"".join((where / name).read_bytes() for name in ("train.jsonl", "traces.jsonl"))
    ).hexdigest()


def run(command: list[str], **env: str) -> None:
    print(f"Running {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": str(WORKSPACE), **env}, check=True)


def billed(stage: str, started: float, usd_per_s: float) -> None:
    elapsed = time.monotonic() - started
    print(f"{stage} took {elapsed:.1f}s, estimated compute ${elapsed * usd_per_s:.2f}", flush=True)


def grpo_recipe(output_dir: Path, steps: int, save_steps: int) -> dict:
    config = safe_load((WORKSPACE / "competition/stage1-grpo.yaml").read_text())
    config["environment_kwargs"]["web_snapshot"] = str(DATA / "train_pages.jsonl")
    config |= {
        "model_name_or_path": str(INIT),
        "dataset": [str(DATA / "train.jsonl")],
        "off_policy_traces": str(DATA / "traces.jsonl"),
        "learning_rate": 5.0e-7,
        "beta": 0.0,
        "max_steps": steps,
        "save_steps": save_steps,
        "save_total_limit": None,
        "output_dir": str(output_dir),
    }
    return config


@app.function(
    image=grpo_image,
    gpu="H100:2",
    cpu=launch.CPUS,
    memory=launch.GRPO_GIB * 1024,
    volumes={str(MOUNT): volume},
    timeout=4 * 3600,
)
def grpo(stage: str, steps: int, save_steps: int, data_sha256: str, deadline_s: float) -> dict:
    os.chdir(WORKSPACE)
    started = time.monotonic()
    if data_digest(DATA) != data_sha256:
        raise ValueError("Training rows or traces differ from the verified set")
    verify_bundle({"train_pages.jsonl"}, DATA)
    out = LANE / stage
    logs = LANE / f"{stage}-logs"
    logs.mkdir(parents=True, exist_ok=True)
    config = grpo_recipe(out, steps, save_steps)
    if any(out.glob("checkpoint-*/trainer_state.json")):
        raise FileExistsError(f"{out} already holds checkpoints")
    (logs / "recipe.yaml").write_text(safe_dump(config, sort_keys=False))
    server = launch._serve(config["model_name_or_path"], logs / "vllm.log", weight_sync=True)
    try:
        launch._wait_healthy(server, logs / "vllm.log")
        subprocess.run(["whitehalo", "probe-server", "http://127.0.0.1:8000"], check=True)
        train_log = logs / "train.log"
        with train_log.open("a") as sink:
            trainer = subprocess.Popen(
                ["whitehalo", "launch", "grpo/environmental", str(logs / "recipe.yaml"), "--nproc", "1"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
                stdout=sink,
                stderr=subprocess.STDOUT,
            )
            returncode = launch._committing(trainer, deadline_s)
        text = train_log.read_text()
        print(text[-8000:], flush=True)
        return {"returncode": returncode, "sec_per_step": launch.sec_per_step(text)}
    finally:
        server.terminate()
        volume.commit()
        rate = 2 * launch.H100_HOUR + launch.CPUS * launch.CORE_HOUR + launch.GRPO_GIB * launch.GIB_HOUR
        billed(stage, started, rate / 3600)


@app.function(image=eval_image, gpu="H100!", cpu=8, memory=32768, volumes={str(MOUNT): volume}, timeout=150 * 60)
def judge(stage: str, models: dict[str, str], seeds: list[int], fresh_seed: int | None) -> None:
    """judge-eval, greedy, for each label=model; the stage-2 gate's command and bundle."""
    started = time.monotonic()
    output = LANE / stage
    try:
        with tempfile.TemporaryDirectory(prefix="halo-luffy8-judge-") as tmp:
            data = Path(tmp) / "hard"
            shutil.copytree(BUNDLE, data)
            for label, model in models.items():
                artifacts = output / label
                artifacts.mkdir(parents=True, exist_ok=False)
                (data / "eval").symlink_to(artifacts, target_is_directory=True)
                flags = [arg for seed in seeds for arg in ("--seed", str(seed))]
                flags += ["--fresh-seed", str(fresh_seed)] if fresh_seed is not None else []
                model_started = time.monotonic()
                run(
                    ["bash", RECIPE, "judge-eval", *flags, model, label],
                    WEB_RESEARCH_HARD=str(data),
                    EVAL_ARGS="--temperature 0",
                    HF_HOME=str(MOUNT / "hf"),
                )
                print(f"{label} judge command took {time.monotonic() - model_started:.1f}s", flush=True)
                if fresh_seed is not None:
                    shutil.copy2(
                        data / f"gen-s{fresh_seed}/contamination.jsonl", artifacts / "generated-contamination.jsonl"
                    )
                (data / "eval").unlink()
                volume.commit()
    finally:
        volume.commit()
        billed(stage, started, H100_USD_PER_S)


@app.local_entrypoint()
def main(
    stage: str,
    steps: int = 3,
    save_steps: int = 3,
    data_sha256: str = "",
    models: str = "",
    seeds: str = "1",
    fresh_seed: int = -1,
    deadline_min: float = 60.0,
) -> None:
    if stage.startswith(("smoke", "train")):
        if len(data_sha256) != 64:
            raise ValueError("Supply data_digest() of the verified training rows and traces")
        print(grpo.remote(stage, steps, save_steps, data_sha256, deadline_min * 60), flush=True)
    elif stage.startswith(("screen", "gate")):
        pairs = dict(pair.split("=", 1) for pair in models.split(","))
        judge.remote(stage, pairs, [int(s) for s in seeds.split()], None if fresh_seed < 0 else fresh_seed)
    else:
        raise ValueError(f"unknown stage {stage}")
