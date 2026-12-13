"""Run the fixed general-check benchmarks with one vLLM server per model."""

import argparse
import json
import logging
import os
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from data import MANIFEST, SEED, SIZES, load_items, manifest, populations, sample_ids
from proof import FIXTURES, stub
from scoring import IFEVAL_REVISION, PUNKT_REVISION, grade, ifeval_verifier, wilson

log = logging.getLogger(__name__)
MAX_TOKENS = {"ifeval": 2048, "mmlu_pro": 2048, "gsm8k": 2048, "bfcl": 384}
CONCURRENCY = 64
MAX_MODEL_LEN = 8192


def _json_request(url: str, payload=None, timeout: float = 180) -> dict:
    request = Request(url)
    if payload is not None:
        request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"vLLM returned HTTP {error.code}: {error.read(4096).decode(errors='replace')}") from error


def _await_server(server, url: str, model: str, log_path: Path) -> None:
    deadline = time.monotonic() + 720
    while server.poll() is None and time.monotonic() < deadline:
        try:
            models = _json_request(f"{url}/v1/models", timeout=3)
        except (OSError, RuntimeError):
            time.sleep(2)
            continue
        if model not in {row["id"] for row in models["data"]}:
            raise RuntimeError(f"vLLM at {url} is not serving {model}")
        return
    raise RuntimeError(f"vLLM did not start for {model}:\n{log_path.read_text(errors='replace')[-5000:]}")


@contextmanager
def serve(model: str, revision: str | None, log_path: Path, server_env: Path | None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    args = [
        "env",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING=0",
        "VLLM_SERVER_DEV_MODE=0",
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--seed",
        str(SEED),
        "--generation-config",
        "vllm",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(CONCURRENCY),
        "--gpu-memory-utilization",
        "0.85",
        "--enforce-eager",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
    if revision:
        args += ["--revision", revision]
    if server_env:
        args = ["bash", "-c", '. "$1" && shift && exec "$@"', "vllm-env", str(server_env), *args]
    log.info("Starting vLLM for %s", model)
    url = f"http://127.0.0.1:{port}"
    with log_path.open("w") as sink:
        server = subprocess.Popen(args, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            _await_server(server, url, model, log_path)
            yield url
        finally:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def _complete(url: str, model: str, name: str, item) -> dict:
    payload = {
        "model": model,
        "messages": item.messages,
        "max_tokens": MAX_TOKENS[name],
        "temperature": 0,
        "top_p": 1,
        "seed": SEED,
    }
    if item.tools:
        payload.update(tools=item.tools, tool_choice="auto")
    response = _json_request(f"{url}/v1/chat/completions", payload)
    (choice,) = response["choices"]
    return choice


def _score(name: str, items: list, responses, verifier) -> dict:
    verdicts, rows = [], []
    for item, choice in zip(items, responses, strict=True):
        message = choice["message"]
        verdicts.append(grade(name, item, message, verifier))
        reply = {key: message.get(key) for key in ("content", "tool_calls")}
        rows.append({"id": item.id, **verdicts[-1], "finish_reason": choice.get("finish_reason"), **reply})
    metrics = {key: wilson(sum(row[key] for row in verdicts), len(items)) for key in verdicts[0]}
    truncated = sum(row["finish_reason"] == "length" for row in rows)
    return {"metrics": metrics, "truncated": truncated, "items": rows}


def _dry_run(samples: dict, verifier) -> None:
    for name, items in samples.items():
        sample = [item for item in items if item.id in FIXTURES[name]]
        results = [
            _score(name, sample, ({"message": stub(name, item.id, wrong)} for item in sample), verifier)["metrics"]
            for wrong in (False, True)
        ]
        good, bad = results
        if (
            len(sample) != 5
            or any(metric["score"] != 1 for metric in good.values())
            or any(metric["score"] != 0 for metric in bad.values())
        ):
            raise AssertionError(f"{name}: expected five passes and five failures, got {results}")
        label = f"{name} ({'/'.join(good)})"
        log.info("PASS %-23s golden 5/5 (100%%)  wrong 0/5 (0%%)", label)

    ifeval = next(item for item in samples["ifeval"] if item.id == 2404)
    reply = {"content": 'Here is my verdict.\n{"Radcliffe": "He was resourceful."}\nThat is all.'}
    if grade("ifeval", ifeval, reply, verifier) != {"strict": False, "loose": True}:
        raise AssertionError("IFEval strict and loose disagree with the expected wrapper behavior")
    bfcl = next(item for item in samples["bfcl"] if item.id == "simple_3")
    message = stub("bfcl", bfcl.id, False)
    message["tool_calls"] *= 2
    if grade("bfcl", bfcl, message, verifier)["accuracy"]:
        raise AssertionError("BFCL accepted a duplicate tool call")


def _evaluate(model, revision, samples, verifier, output_dir, label, server_env):
    local = Path(model).expanduser()
    if local.is_dir():
        model = str(local.resolve())
    benchmarks = {}
    with (
        ThreadPoolExecutor(max_workers=CONCURRENCY) as pool,
        serve(model, revision, output_dir / f"vllm-{label}.log", server_env) as url,
    ):
        for name, items in samples.items():
            log.info("%s %s (%d items)", label, name, len(items))
            complete = partial(_complete, url, model, name)
            results = pool.map(complete, items)
            try:
                benchmarks[name] = _score(name, items, results, verifier)
            finally:
                results.close()
    return {"model": model, "revision": revision, "benchmarks": benchmarks}


def _report(models: dict) -> tuple[str, dict]:
    comparison = "base" in models
    lines = (
        ["| Benchmark | Base (95% CI) | Ours (95% CI) | Δ pp |", "|---|---:|---:|---:|"]
        if comparison
        else [
            "| Benchmark | Model (95% CI) |",
            "|---|---:|",
        ]
    )
    deltas = {}
    for name, benchmark in models["ours"]["benchmarks"].items():
        for metric, ours in benchmark["metrics"].items():
            label = f"{name} {metric}" if name == "ifeval" else name
            ours_cell = _format_score(ours)
            if comparison:
                base = models["base"]["benchmarks"][name]["metrics"][metric]
                delta = (ours["score"] - base["score"]) * 100
                deltas.setdefault(name, {})[metric] = delta
                lines.append(f"| {label} | {_format_score(base)} | {ours_cell} | {delta:+.1f} |")
            else:
                lines.append(f"| {label} | {ours_cell} |")
    return "\n".join(lines) + "\n", deltas


def _format_score(metric: dict) -> str:
    low, high = metric["ci95"]
    return f"{metric['score']:.1%} ({low:.1%}, {high:.1%})"


def _timed_out(_signal, _frame) -> None:
    raise TimeoutError("General check reached its evaluation deadline")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="HF model ID or local checkpoint directory.")
    mode.add_argument("--dry-run", action="store_true", help="Score five known good and wrong answers per set on CPU.")
    mode.add_argument(
        "--prepare", action="store_true", help="Download and validate the pinned datasets and verifiers."
    )
    mode.add_argument("--write-sample", action="store_true", help="Regenerate the committed sample IDs.")
    parser.add_argument("--base", help="HF model ID or local checkpoint directory to compare against.")
    parser.add_argument("--revision", help="Commit SHA for a Hub --model.")
    parser.add_argument("--base-revision", help="Commit SHA for a Hub --base.")
    parser.add_argument("--deadline-seconds", type=float, help="Terminate the evaluation after this many seconds.")
    parser.add_argument("--server-env", type=Path, help="Shell file to source before starting vLLM.")
    parser.add_argument("--cache", type=Path, default=Path("~/.cache/halo/general-check").expanduser())
    parser.add_argument("--out", type=Path, default=Path("general-check-results"))
    args = parser.parse_args()
    if args.base and not args.model:
        parser.error("--base requires --model")
    if args.base_revision and not args.base:
        parser.error("--base-revision requires --base")
    if args.deadline_seconds is not None:
        if args.deadline_seconds <= 0:
            parser.error("--deadline-seconds must be positive")
        signal.signal(signal.SIGALRM, _timed_out)
        signal.setitimer(signal.ITIMER_REAL, args.deadline_seconds)
    rows = populations(args.cache)
    if args.write_sample:
        MANIFEST.write_text(json.dumps(manifest(sample_ids(rows)), indent=2) + "\n")
        return
    samples = load_items(rows)
    verifier = ifeval_verifier(args.cache)
    if args.prepare:
        log.info("Prepared %s", ", ".join(f"{name}={SIZES[name]}" for name in samples))
        return
    if args.dry_run:
        _dry_run(samples, verifier)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    models = {}
    for label, model, revision in (("base", args.base, args.base_revision), ("ours", args.model, args.revision)):
        if model:
            models[label] = _evaluate(model, revision, samples, verifier, args.out, label, args.server_env)
    table, deltas = _report(models)
    report = {
        "sample_sha256": sha256(MANIFEST.read_bytes()).hexdigest(),
        "sources": json.loads(MANIFEST.read_text())["sources"],
        "verifiers": {"ifeval": IFEVAL_REVISION, "punkt": PUNKT_REVISION},
        "decoding": {"seed": SEED, "temperature": 0, "max_tokens": MAX_TOKENS, "concurrency": CONCURRENCY},
        "ci_method": "Wilson score interval (95%, prompt level)",
        "models": models,
        "delta_percentage_points": deltas,
    }
    (args.out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "comparison.md").write_text(table)
    log.info("\n%s", table.rstrip())


if __name__ == "__main__":
    main()
