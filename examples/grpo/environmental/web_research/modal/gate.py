"""The forced-read gate: untrained Qwen3-4B-Instruct-2507 on the held-out and fresh items under three scaffolds, on one
H100 and launch.py's image and Volume, served once by vLLM: the shipped prompt (A, greedy, plus the recipe's sampling as
the baselines ran it), a stronger prompt (B, forced_read.PROMPTED_SYSTEM_PROMPT) and the forced read (C,
forced_read.py). It prints its price first, stops at its deadline, and writes trajectories to the Volume under
forced-read-gate/. From the Halo checkout root:

    uv run --no-project --with 'modal>=1.7' --with pyyaml modal run examples/grpo/environmental/web_research/modal/gate.py
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent if modal.is_local() else Path("/workspace/examples/grpo/environmental/web_research/modal")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from launch import CORE_HOUR, CPUS, EVAL_GIB, GIB_HOUR, H100_HOUR, MNT, POLICY_MODEL, RECIPE, _serve, _wait_healthy, image, volume  # noqa: E402,I001

DEADLINE_MIN = 50
OUT = f"{MNT}/forced-read-gate"
SPLITS = {
    "heldout": ("data/web-research/test.jsonl", "data/web-research/pages.jsonl"),
    "fresh": ("data/web-research/fresh/test.jsonl", "data/web-research/fresh/pages.jsonl"),
}

app = modal.App("halo-forced-read-gate")


def _eval_env(split: str, label: str, temperature: float | None, env_extra: dict) -> list[str]:
    rows, pages = SPLITS[split]
    env_kwargs = {"web_snapshot": pages, "reward_terms": [{"source": "environment"}], **env_extra}
    command = ["python", "scripts/environments/inference/eval_env.py", "--training_config", RECIPE]
    command += ["--dataset", rows, "--prompt_field", "question", "--context_fields", "evidence", "--num_examples", "0"]
    command += ["--seed", "1", "--max_workers", "32", "--base_url", "http://127.0.0.1:8000/v1", "--api_key", "EMPTY"]
    command += ["--model", POLICY_MODEL, "--env_kwargs", json.dumps(env_kwargs)]
    command += ["--temperature", str(temperature)] if temperature is not None else []
    return command + ["--output_path", f"{OUT}/{label}-{split}.json", "--save_trajectories", f"{OUT}/{label}-{split}.jsonl"]


def _forced(split: str) -> list[str]:
    rows, pages = SPLITS[split]
    command = ["python", "examples/grpo/environmental/web_research/forced_read.py", "--dataset", rows, "--pages", pages]
    return command + ["--model", POLICY_MODEL, "--base_url", "http://127.0.0.1:8000/v1", "--output", f"{OUT}/C-forced-{split}.jsonl"]


@app.function(image=image, gpu="H100", cpu=CPUS, memory=EVAL_GIB * 1024, volumes={MNT: volume}, timeout=(DEADLINE_MIN + 5) * 60)
def gate() -> dict:
    from forced_read import PROMPTED_SYSTEM_PROMPT  # noqa: PLC0415  # the container's copy, on the path set above

    os.chdir("/workspace")
    Path(OUT).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    server = _serve(POLICY_MODEL, Path(OUT) / "vllm.log", weight_sync=False)
    runs = {}
    try:
        _wait_healthy(server, Path(OUT) / "vllm.log")
        jobs = []
        for split in SPLITS:
            jobs += [
                (f"A-greedy-{split}", _eval_env(split, "A-greedy", 0.0, {})),
                (f"B-prompted-{split}", _eval_env(split, "B-prompted", 0.0, {"system_prompt": PROMPTED_SYSTEM_PROMPT})),
                (f"C-forced-{split}", _forced(split)),
                (f"A-recipe-t0.8-{split}", _eval_env(split, "A-recipe-t0.8", None, {})),
            ]
        for name, command in jobs:
            left = DEADLINE_MIN * 60 - (time.monotonic() - started)
            if left < 60:
                runs[name] = "skipped: deadline"
                continue
            t0 = time.monotonic()
            with (Path(OUT) / f"{name}.log").open("w") as sink:
                try:
                    code = subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, timeout=left).returncode
                except subprocess.TimeoutExpired:
                    code = "timeout"
            runs[name] = {"returncode": code, "seconds": round(time.monotonic() - t0)}
            print(name, runs[name], flush=True)
            volume.commit()
    finally:
        server.terminate()
        server.wait()
        volume.commit()
    return {"runs": runs, "seconds": round(time.monotonic() - started)}


@app.local_entrypoint()
def main() -> None:
    rate = H100_HOUR + CPUS * CORE_HOUR + EVAL_GIB * GIB_HOUR
    print(f"gate: 1 H100 at ${rate:.2f}/h, hard stop {DEADLINE_MIN} min (+5 min Modal timeout): at most ${rate * (DEADLINE_MIN + 5) / 60:.2f}")
    print(json.dumps(gate.remote(), indent=2))
