"""Stage 4: online GRPO in the web-research environment, starting from the stage-2 RFT weights.

Stages: ``sample`` draws eight episodes per hard training row from the RFT model at the training temperature;
``build_grpo4.py`` keeps the rows whose eight draws disagree; ``smoke``/``train`` run Halo's environmental GRPO on two
H100s the way stage 1 did (launch.py's image and server); ``screen`` and ``gate`` score checkpoints with judge-eval.
"""

# ruff: noqa: T201
import hashlib
import json
import os
import re
import shutil
import signal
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
LANE = MOUNT / "grpo4-2026-12-13"
BUNDLE = Path("/grpo4-bundle")
DATA = WORKSPACE / "data/grpo4"
RFT = "checkpoints/rft-2026-12-11/merged"
RECIPE = "examples/grpo/environmental/web_research/run.sh"
H100_USD_PER_S = 0.001192 + 8 * 0.0000131 + 32 * 0.00000222

app = modal.App("halo-grpo4-2026-12-13")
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
    train_rows = Path(os.environ.get("GRPO4_TRAIN", ROOT / "competition/grpo4-train.jsonl"))
    if train_rows.is_file():
        grpo_image = grpo_image.add_local_file(train_rows, str(DATA / "train.jsonl")).add_local_file(
            bundle / "train_pages.jsonl", str(DATA / "train_pages.jsonl")
        )


def verify_bundle(names: set[str], where: Path) -> None:
    pinned = (WORKSPACE / Path(RECIPE).with_name("hard-bundle.sha256")).read_text().splitlines()
    sums = [line for line in pinned if line.split()[-1] in names]
    if len(sums) != len(names):
        raise ValueError(f"Expected {len(names)} pinned inputs, got {sums}")
    subprocess.run(["sha256sum", "--check"], cwd=where, input="\n".join(sums) + "\n", text=True, check=True)


def run(command: list[str], **env: str) -> None:
    print(f"Running {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": str(WORKSPACE), **env}, check=True)


def billed(stage: str, started: float, usd_per_s: float) -> None:
    elapsed = time.monotonic() - started
    print(f"{stage} took {elapsed:.1f}s, estimated compute ${elapsed * usd_per_s:.2f}", flush=True)


@app.function(image=eval_image, gpu="H100!", cpu=8, memory=32768, volumes={str(MOUNT): volume}, timeout=90 * 60)
def sample(temperature: str, families: list[str], init: str = RFT, tag: str = "") -> list[dict]:
    """Eight draws of ``init`` per hard training row (of ``families``, all if empty) at ``temperature``."""
    started = time.monotonic()
    out = LANE / f"{tag}sample-t{temperature}{'-' + '-'.join(families) if families else ''}"
    out.mkdir(parents=True, exist_ok=True)
    try:
        verify_bundle({"train.jsonl", "train_pages.jsonl"}, BUNDLE)
        shutil.copy2(BUNDLE / "train_pages.jsonl", out / "train_pages.jsonl")
        rows = [json.loads(line) for line in (BUNDLE / "train.jsonl").read_text().splitlines()]
        rows = [row for row in rows if not families or row["subfamily"] in families]
        (out / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        run(
            ["bash", RECIPE, "rft-sample", str(MOUNT / init), str(out / "rows.jsonl")],
            WEB_RESEARCH_DATA=str(out),
            RFT_TEMPERATURE=temperature,
            HF_HOME=str(MOUNT / "hf"),
        )
        _, *episodes = [json.loads(line) for line in (out / "eval/rft-train-s7.jsonl").read_text().splitlines()]
        draws: dict[int, list[dict]] = {}
        for episode in episodes:
            research = episode["info"].get("research") or {}
            calls = sum(len(m.get("tool_calls") or []) for m in episode["messages"] if m["role"] == "assistant")
            draws.setdefault(int(episode["index"]), []).append(
                {
                    "reward": episode["reward"],
                    "supported": bool(research.get("supported")),
                    "abstained": bool(research.get("abstained")),
                    "calls": calls,
                }
            )
        return [
            {"index": i, "question": row["question"], "subfamily": row["subfamily"], "draws": draws.get(i, [])}
            for i, row in enumerate(rows)
        ]
    finally:
        volume.commit()
        billed("sample", started, H100_USD_PER_S)


def _readings(text: str, key: str) -> list[float]:
    return [float(v) for v in re.findall(rf"'{re.escape(key)}': '?([0-9.e-]+)", text)]


def _guarded(trainer: subprocess.Popen, train_log: Path, deadline_s: float, abstain_max: float) -> int | str:
    """Waits for the trainer, committing the Volume every two minutes, and interrupts it at the deadline or on a
    collapse: three steps in a row with over 90% equal-reward groups, or a three-step mean abstain rate over
    ``abstain_max`` (0 = off). Returns the trainer's exit code, or the reason it was stopped."""
    started = last_commit = time.monotonic()
    while trainer.poll() is None:
        time.sleep(15)
        if time.monotonic() - last_commit > 120:
            volume.commit()
            last_commit = time.monotonic()
        text = train_log.read_text()
        equal, abstained = _readings(text, "sampling/degenerate_group_frac"), _readings(text, "outcome/abstained")
        reason = None
        if len(equal) >= 3 and min(equal[-3:]) > 0.9:
            reason = f"collapse: equal-reward groups {equal[-3:]} at step {len(equal)}"
        elif abstain_max and len(abstained) >= 3 and sum(abstained[-3:]) / 3 > abstain_max:
            reason = f"collapse: abstain rate {abstained[-3:]} over {abstain_max:.3f} at step {len(abstained)}"
        elif time.monotonic() - started > deadline_s:
            reason = f"deadline of {deadline_s / 60:.0f} min"
        if reason:
            print(f"stopping the trainer: {reason}", flush=True)
            trainer.send_signal(signal.SIGINT)
            try:
                trainer.wait(timeout=300)
            except subprocess.TimeoutExpired:
                trainer.kill()
            return reason
    return trainer.returncode


@app.function(image=eval_image, cpu=4, memory=8192, timeout=30 * 60)
def unit(paths: list[str]) -> None:
    run(["pip", "install", "-q", "pytest>=9.0.1,<10", "anyio", "pytest-xdist"])
    run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *paths])


def grpo_recipe(output_dir: Path, steps: int, save_steps: int, init: str, abstention_penalty: float) -> dict:
    config = safe_load((WORKSPACE / "competition/stage1-grpo.yaml").read_text())
    config["environment_kwargs"]["web_snapshot"] = str(DATA / "train_pages.jsonl")
    if abstention_penalty:
        config["environment_kwargs"]["abstention_penalty"] = abstention_penalty
    config |= {
        "model_name_or_path": str(MOUNT / init),
        "dataset": [str(DATA / "train.jsonl")],
        "rollout_temperature": 1.0,
        "learning_rate": 5.0e-7,
        "beta": 0.01,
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
def grpo(
    stage: str,
    steps: int,
    save_steps: int,
    train_sha256: str,
    deadline_s: float,
    init: str = RFT,
    abstention_penalty: float = 0.0,
    abstain_max: float = 0.0,
) -> dict:
    os.chdir(WORKSPACE)
    started = time.monotonic()
    if hashlib.sha256((DATA / "train.jsonl").read_bytes()).hexdigest() != train_sha256:
        raise ValueError("Training rows differ from the verified GRPO set")
    verify_bundle({"train_pages.jsonl"}, DATA)
    out = LANE / stage
    logs = LANE / "logs" / stage
    logs.mkdir(parents=True, exist_ok=True)
    config = grpo_recipe(out, steps, save_steps, init, abstention_penalty)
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
            returncode = _guarded(trainer, train_log, deadline_s, abstain_max)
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
        with tempfile.TemporaryDirectory(prefix="halo-grpo4-judge-") as tmp:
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
    train_sha256: str = "",
    models: str = "",
    seeds: str = "1",
    fresh_seed: int = -1,
    deadline_min: float = 60.0,
    temperature: str = "0.8",
    families: str = "",
    init: str = RFT,
    tag: str = "",
    abstention_penalty: float = 0.0,
    abstain_max: float = 0.0,
    spawn: bool = False,
) -> None:
    if stage == "unit":
        unit.remote(models.split(","))
    elif stage == "sample":
        summary = sample.remote(temperature, families.split(",") if families else [], init, tag)
        target = Path(os.environ.get("GRPO4_SAMPLE_OUT", "grpo4-sample.json"))
        target.write_text(json.dumps(summary))
        print(f"wrote {len(summary)} rows to {target}", flush=True)
    elif stage.startswith(("smoke", "train")):
        if len(train_sha256) != 64:
            raise ValueError("Supply the verified GRPO training rows' SHA-256")
        args = (stage, steps, save_steps, train_sha256, deadline_min * 60, init, abstention_penalty, abstain_max)
        if spawn:
            print(f"spawned {stage}: {grpo.spawn(*args).object_id}", flush=True)
        else:
            print(grpo.remote(*args), flush=True)
    elif stage.startswith(("screen", "gate")):
        pairs = dict(pair.split("=", 1) for pair in models.split(","))
        judge.remote(stage, pairs, [int(s) for s in seeds.split()], None if fresh_seed < 0 else fresh_seed)
    else:
        raise ValueError(f"unknown stage {stage}")
