"""The shortcut audit of four Halo environments, each on its own Modal L4, the smallest GPU that serves Qwen3-4B at 32k context.
Reuses launch.py's image, Volume and vLLM server. Needs data/web-research/{,hard/}{test,pages}.jsonl and
data/shortcut-audit/{gsm8k.jsonl,mmlu.parquet} in the checkout. From the Halo checkout root:

    uv run --no-project --with 'modal>=1.7' --with pyyaml modal run \\
        examples/grpo/environmental/web_research/modal/shortcut_audit.py [--examples 5]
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

from launch import CORE_HOUR, CPUS, EVAL_GIB, GIB_HOUR, MNT, POLICY_MODEL, _serve, _wait_healthy, image, volume  # noqa: E402,I001  # fmt: skip

L4_HOUR = 0.000222 * 3600
DEADLINE_MIN = 150
OUT = f"{MNT}/shortcut-audit"
WEB = '{{"web_snapshot": "{}", "reward_terms": [{{"source": "environment"}}]}}'
WEB_ARGS = ["--env_type", "web_research", "--prompt_field", "question", "--context_fields", "evidence", "source_url",
            "--max_turns", "6", "--max_tokens", "2048"]
AUDITS = {
    "web-easy": [*WEB_ARGS, "--dataset", "data/web-research/test.jsonl", "--label", "easy",
                 "--env_kwargs", WEB.format("data/web-research/pages.jsonl")],
    "web-hard": [*WEB_ARGS, "--dataset", "data/web-research/hard/test.jsonl", "--label", "hard",
                 "--env_kwargs", WEB.format("data/web-research/hard/pages.jsonl")],
    "react-math": ["--env_type", "react_math", "--dataset", "data/shortcut-audit/gsm8k.jsonl",
                   "--prompt_field", "question", "--label", "gsm8k", "--max_tokens", "2048"],
    "exam-qa": ["--env_type", "exam_qa", "--dataset", "data/shortcut-audit/mmlu.parquet", "--prompt_field", "question",
                "--context_fields", "choices", "--label", "mmlu", "--max_tokens", "2048"],
}
SAMPLES = {"web-easy": 0, "web-hard": 0, "react-math": 300, "exam-qa": 300}

app = modal.App("halo-shortcut-audit")


@app.function(image=image, gpu="L4", cpu=CPUS, memory=EVAL_GIB * 1024, volumes={MNT: volume},
              timeout=(DEADLINE_MIN + 10) * 60)
def audit(name: str, examples: int | None) -> dict:
    os.chdir("/workspace")
    out = Path(OUT) / ("smoke" if examples else "full")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    server = _serve(POLICY_MODEL, out / f"{name}-vllm.log", weight_sync=False)
    try:
        _wait_healthy(server, out / f"{name}-vllm.log")
        command = [sys.executable, "-m", "scripts.environments.inference.shortcut_audit", *AUDITS[name],
                   "--model", POLICY_MODEL, "--workers", "32", "--output", str(out / name),
                   "--num_examples", str(examples or SAMPLES[name])]
        left = DEADLINE_MIN * 60 - (time.monotonic() - started)
        with (out / f"{name}.log").open("w") as sink:
            try:
                code = subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, timeout=left).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
    finally:
        server.terminate()
        server.wait()
        volume.commit()
    run = {"returncode": code, "seconds": round(time.monotonic() - started)}
    if code != 0:
        return {**run, "log": (out / f"{name}.log").read_text()[-3000:]}
    return {**run, "report": json.loads((out / f"{name}.json").read_text())}


@app.local_entrypoint()
def main(examples: int = 0, output: str = "") -> None:
    rate = L4_HOUR + CPUS * CORE_HOUR + EVAL_GIB * GIB_HOUR
    print(f"shortcut audit: {len(AUDITS)} L4s at ${rate:.2f}/h each, hard stop {DEADLINE_MIN} min: at most "
          f"${len(AUDITS) * rate * (DEADLINE_MIN + 10) / 60:.2f}")
    results = dict(zip(AUDITS, audit.starmap((name, examples or None) for name in AUDITS), strict=True))
    if output:
        Path(output).write_text(json.dumps(results, indent=2) + "\n")
    for name, run in results.items():
        report = run.get("report")
        print(name, run["returncode"], f"{run['seconds']} s",
              report and (report["rates"], report["shortcut_ratio"], report["verdict"]), run.get("log", ""))
