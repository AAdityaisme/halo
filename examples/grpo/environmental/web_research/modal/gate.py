"""The forced-read gate: untrained Qwen3-4B-Instruct-2507 on a suite's held-out and fresh items under its scaffolds, on
one H100 and launch.py's image and Volume, served once by vLLM: the shipped prompt (A, greedy), a stronger prompt (B,
forced_read.PROMPTED_SYSTEM_PROMPT) and the forced read (C, forced_read.py); the v3 suite adds the recipe's sampling
as the baselines ran it, the hard suite (build_hard_web_qa.py) the oracle read (D, ``forced_read.py --oracle``). It
prints its price first, stops at its deadline, and writes trajectories to the Volume under the suite's folder. From
the Halo checkout root:

    uv run --no-project --with 'modal>=1.7' --with pyyaml modal run examples/grpo/environmental/web_research/modal/gate.py [--suite hard]
"""

# ruff: noqa: T201  # a Modal CLI: its printed price and results are its interface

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

from launch import CORE_HOUR, CPUS, EVAL_GIB, GIB_HOUR, H100_HOUR, MNT, POLICY_MODEL, RECIPE, _serve, _wait_healthy, image, volume  # noqa: E402,I001  # fmt: skip

DEADLINE_MIN = {"v3": 50, "hard": 75}
OUT = {"v3": f"{MNT}/forced-read-gate", "hard": f"{MNT}/hard-gate"}
SUITES = {
    "v3": {
        "heldout": ("data/web-research/test.jsonl", "data/web-research/pages.jsonl"),
        "fresh": ("data/web-research/fresh/test.jsonl", "data/web-research/fresh/pages.jsonl"),
    },
    "hard": {
        "heldout": ("data/web-research/hard/test.jsonl", "data/web-research/hard/pages.jsonl"),
        "fresh": ("data/web-research/hard/fresh/test.jsonl", "data/web-research/hard/fresh/pages.jsonl"),
    },
}

app = modal.App("halo-forced-read-gate")


def _eval_env(suite: str, split: str, label: str, temperature: float | None, env_extra: dict) -> list[str]:
    rows, pages = SUITES[suite][split]
    env_kwargs = {"web_snapshot": pages, "reward_terms": [{"source": "environment"}], **env_extra}
    command = ["python", "scripts/environments/inference/eval_env.py", "--training_config", RECIPE]
    command += ["--dataset", rows, "--prompt_field", "question", "--context_fields", "evidence", "--num_examples", "0"]
    command += ["--seed", "1", "--max_workers", "32", "--base_url", "http://127.0.0.1:8000/v1", "--api_key", "EMPTY"]
    command += ["--model", POLICY_MODEL, "--env_kwargs", json.dumps(env_kwargs)]
    command += ["--temperature", str(temperature)] if temperature is not None else []
    out = OUT[suite]
    return command + [
        "--output_path",
        f"{out}/{label}-{split}.json",
        "--save_trajectories",
        f"{out}/{label}-{split}.jsonl",
    ]


def _forced(suite: str, split: str, label: str, extra: list[str]) -> list[str]:
    rows, pages = SUITES[suite][split]
    command = [
        "python",
        "examples/grpo/environmental/web_research/forced_read.py",
        "--dataset",
        rows,
        "--pages",
        pages,
    ]
    command += ["--model", POLICY_MODEL, "--base_url", "http://127.0.0.1:8000/v1", *extra]
    return command + ["--output", f"{OUT[suite]}/{label}-{split}.jsonl"]


@app.function(
    image=image,
    gpu="H100",
    cpu=CPUS,
    memory=EVAL_GIB * 1024,
    volumes={MNT: volume},
    timeout=(max(DEADLINE_MIN.values()) + 5) * 60,
)
def gate(suite: str) -> dict:
    from forced_read import PROMPTED_SYSTEM_PROMPT  # noqa: PLC0415  # the container's copy, on the path set above

    os.chdir("/workspace")
    out = Path(OUT[suite])
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    server = _serve(POLICY_MODEL, out / "vllm.log", weight_sync=False)
    runs = {}
    try:
        _wait_healthy(server, out / "vllm.log")
        jobs = []
        for split in SUITES[suite]:
            jobs += [
                (f"A-greedy-{split}", _eval_env(suite, split, "A-greedy", 0.0, {})),
                (
                    f"B-prompted-{split}",
                    _eval_env(suite, split, "B-prompted", 0.0, {"system_prompt": PROMPTED_SYSTEM_PROMPT}),
                ),
                (f"C-forced-{split}", _forced(suite, split, "C-forced", [])),
            ]
            jobs += [
                (f"A-recipe-t0.8-{split}", _eval_env(suite, split, "A-recipe-t0.8", None, {}))
                if suite == "v3"
                else (f"D-oracle-{split}", _forced(suite, split, "D-oracle", ["--oracle"]))
            ]
        for name, command in jobs:
            left = DEADLINE_MIN[suite] * 60 - (time.monotonic() - started)
            if left < 60:
                runs[name] = "skipped: deadline"
                continue
            t0 = time.monotonic()
            with (out / f"{name}.log").open("w") as sink:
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
def main(suite: str = "v3") -> None:
    rate = H100_HOUR + CPUS * CORE_HOUR + EVAL_GIB * GIB_HOUR
    minutes = DEADLINE_MIN[suite]
    print(
        f"gate {suite}: 1 H100 at ${rate:.2f}/h, hard stop {minutes} min (+5 min Modal timeout): at most ${rate * (minutes + 5) / 60:.2f}"
    )
    print(json.dumps(gate.remote(suite), indent=2))
