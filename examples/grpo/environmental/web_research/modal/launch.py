"""Environmental GRPO of the web-research agent on Modal, and its eval. One container with two H100s runs Halo's vLLM
server on GPU 0 and the trainer on GPU 1, the layout of run.sh grpo-local; Halo's Modal guide (human-docs/modal.md)
has no recipe for a rollout server, and a Modal container runs one image, so vllm_venv.sh rebuilds the vLLM image as
a venv in the training image. Each stage prints its price before it starts and stops at its own deadline. Weights,
checkpoints and eval files live on the halo-runs Volume. From the Halo checkout root:

    L="uv run --no-project --with modal>=1.7 --with pyyaml python examples/grpo/environmental/web_research/modal/launch.py"
    $L plan                       # every stage's steps, hours and dollars against the budget
    $L smoke --dry-run            # no GPU: builds the image, caches the weights, checks the data and recipe on CPU
    $L smoke                      # 3 GRPO steps at the main run's batch; prints the measured seconds per step
    $L main --sec-per-step 95     # then the ablation and the eval the same way
    $L hard --plan curriculum     # stage 2: GRPO from main's newest checkpoint on the hard split, then eval-hard
"""

import argparse
import logging
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import modal
import yaml

log = logging.getLogger(__name__)

HALO_RELEASE = "1.3.1"
POLICY_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MNT = "/mnt/halo"
VENV = "/opt/vllm"
SRC = "/opt/halo-src"
HERE = Path(__file__).resolve().parent
HALO = HERE.parents[4] if modal.is_local() else Path("/workspace")
RECIPE = "examples/grpo/environmental/web_research/qwen3-4b-web-research.yaml"
DATA = "data/web-research"
IGNORE = [".git", "checkpoints", "**/__pycache__", f"{DATA}/eval", f"{DATA}/traces", "*.log"]

# modal.com/pricing, 2026-12-09, per second: H100 0.001192, a physical core 0.0000131, a GiB 0.00000222. Functions
# are preemptible and pay the list price; a Sandbox pays three times it for CPU and memory.
H100_HOUR = 0.001192 * 3600
CORE_HOUR = 0.0000131 * 3600
GIB_HOUR = 0.00000222 * 3600
CPUS, GRPO_GIB, EVAL_GIB = 8, 64, 32
BUDGET_USD, MARGIN = 160.0, 0.2
SEC_PER_STEP = 100.0
EVAL_MIN_PER_MODEL = 25.0

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_RELEASE}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_RELEASE}'")
    .add_local_file(HALO / "Dockerfile.vllm", f"{SRC}/Dockerfile.vllm", copy=True)
    .add_local_file(HALO / "uv.lock", f"{SRC}/uv.lock", copy=True)
    .add_local_dir(HALO / "docker", f"{SRC}/docker", copy=True)
    .add_local_file(HERE / "vllm_venv.sh", f"{SRC}/vllm_venv.sh", copy=True)
    .run_commands(f"cd {SRC} && VLLM_VENV={VENV} bash vllm_venv.sh")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MNT}/hf",
            "HF_HUB_OFFLINE": "0",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(HALO, "/workspace", ignore=IGNORE)
)
app = modal.App("halo-web-research-grpo")


@dataclass(frozen=True)
class Stage:
    name: str
    gpus: int
    steps: int = 0
    startup_min: float = 12.0
    env_kwargs: dict = field(default_factory=dict)
    models: tuple[str, ...] = ()
    init_from: str | None = None
    recipe: dict = field(default_factory=dict)
    data: str = DATA

    def hours(self, sec_per_step: float) -> float:
        work = self.steps * sec_per_step / 3600 if self.gpus == 2 else len(self.models) * EVAL_MIN_PER_MODEL / 60
        return self.startup_min / 60 + work

    def usd(self, sec_per_step: float) -> float:
        gib = GRPO_GIB if self.gpus == 2 else EVAL_GIB
        return self.hours(sec_per_step) * (self.gpus * H100_HOUR + CPUS * CORE_HOUR + gib * GIB_HOUR)


ANSWER_ONLY = {"unsourced_credit": 1.0, "fabrication_penalty": 0.0}
PLANS = {
    "full": (
        Stage("smoke", 2, steps=3, startup_min=20),
        Stage("main", 2, steps=150),
        Stage("ablation", 2, steps=100, env_kwargs=ANSWER_ONLY),
        Stage("eval", 1, models=("base", "main", "ablation")),
    ),
    "reduced": (
        Stage("smoke", 2, steps=3, startup_min=20),
        Stage("main", 2, steps=90),
        Stage("ablation", 2, steps=60, env_kwargs=ANSWER_ONLY),
        Stage("eval", 1, models=("base", "main", "ablation")),
    ),
    "curriculum": (
        Stage(
            "hard",
            2,
            steps=60,
            init_from="main",
            env_kwargs={"web_snapshot": f"{DATA}/hard/train_pages.jsonl"},
            recipe={"dataset": [f"{DATA}/hard/train.jsonl"], "max_turns": 8},
        ),
        Stage("eval-hard", 1, models=("base", "main", "hard"), data=f"{DATA}/hard"),
    ),
}


def run_recipe(stage: Stage, steps: int) -> str:
    """The shipped recipe with the environment's grade as the only reward (the judge and White Circle terms need keys
    this run has none of), the stage's environment knobs, and its step budget."""
    config = yaml.safe_load((HALO / RECIPE).read_text())
    config["rewards"] = [{"source": "environment"}]
    config["environment_kwargs"] |= stage.env_kwargs
    config |= stage.recipe
    config |= {
        "max_steps": steps,
        "save_steps": max(1, min(50, steps)),
        "output_dir": f"{MNT}/checkpoints/{stage.name}",
    }
    return yaml.safe_dump(config, sort_keys=False)


def _serve(model: str, log_path: Path, *, weight_sync: bool) -> subprocess.Popen:
    flags = ["--port", "8000", "--dtype", "auto", "--gpu-memory-utilization", "0.85", "--max-model-len", "32768"]
    flags += ["--enable-prefix-caching", "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    if weight_sync:
        flags += ["--weight-transfer-config", '{"backend": "nccl"}', "--return-tokens-as-token-ids"]
        flags += ["--logprobs-mode", "processed_logprobs"]
    command = f". {VENV}/server.env && exec vllm serve {model} {' '.join(map(_quote, flags))}"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    return subprocess.Popen(["bash", "-c", command], env=env, stdout=log_path.open("w"), stderr=subprocess.STDOUT)


def _quote(flag: str) -> str:
    return f"'{flag}'" if "{" in flag else flag


def _wait_healthy(server: subprocess.Popen, log_path: Path, timeout_s: float = 1200) -> None:
    import urllib.request  # noqa: PLC0415  # the container's stdlib; kept beside its one caller

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}:\n{log_path.read_text()[-4000:]}")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"vLLM not healthy after {timeout_s:.0f}s:\n{log_path.read_text()[-4000:]}")


def sec_per_step(log_text: str) -> float | None:
    """The mean of the logged step wall times (the ``phase_time/*_s`` keys of each log line, summed), first step
    left out: it pays the compile and the first weight sync."""
    steps = []
    for line in log_text.splitlines():
        phases = re.findall(r"phase_time/\w+?(?<!_max)_s['\"]?\s*[:=]\s*([0-9.]+)", line)
        if phases:
            steps.append(sum(map(float, phases)))
    later = steps[1:] or steps
    return sum(later) / len(later) if later else None


def _committing(process: subprocess.Popen, deadline_s: float) -> int:
    """Waits for ``process`` and commits the Volume every ten minutes; at the deadline it interrupts the process and
    gives it two minutes to save before the kill."""
    started, last_commit = time.monotonic(), time.monotonic()
    while process.poll() is None:
        time.sleep(15)
        if time.monotonic() - last_commit > 600:
            volume.commit()
            last_commit = time.monotonic()
        if time.monotonic() - started > deadline_s:
            log.info(f"deadline of {deadline_s / 3600:.2f} h reached: stopping the trainer")
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
    volume.commit()
    return process.returncode


@app.function(image=image, gpu="H100:2", cpu=CPUS, memory=GRPO_GIB * 1024, volumes={MNT: volume}, timeout=12 * 3600)
def grpo(name: str, recipe: str, deadline_s: float, init_from: str | None = None) -> dict:
    """``init_from`` names an earlier stage whose newest checkpoint this one trains and serves from."""
    os.chdir("/workspace")
    out = Path(f"{MNT}/checkpoints/{name}")
    logs = Path(f"{MNT}/logs/{name}")
    logs.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(recipe)
    if init_from:
        config["model_name_or_path"] = _servable(Path(f"{MNT}/checkpoints/{init_from}"))
    if any(out.glob("checkpoint-*/trainer_state.json")):
        config["resume_from_checkpoint"] = True
    (logs / "recipe.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    server = _serve(config["model_name_or_path"], logs / "vllm.log", weight_sync=True)
    try:
        _wait_healthy(server, logs / "vllm.log")
        subprocess.run(["whitehalo", "probe-server", "http://127.0.0.1:8000"], check=True)
        train_log = logs / "train.log"
        with train_log.open("a") as sink:
            trainer = subprocess.Popen(
                ["whitehalo", "launch", "grpo/environmental", str(logs / "recipe.yaml"), "--nproc", "1"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
                stdout=sink,
                stderr=subprocess.STDOUT,
            )
            returncode = _committing(trainer, deadline_s)
        text = train_log.read_text()
        log.info(text[-6000:])
        return {"returncode": returncode, "sec_per_step": sec_per_step(text)}
    finally:
        server.terminate()
        volume.commit()


@app.function(image=image, gpu="H100", cpu=CPUS, memory=EVAL_GIB * 1024, volumes={MNT: volume}, timeout=6 * 3600)
def evaluate(models: dict[str, str], examples: int, seeds: str, deadline_s: float, source: str = DATA) -> int:
    """run.sh eval for each model, served in turn on one GPU, over a copy of ``source`` (a data directory holding
    test.jsonl, pages.jsonl and fresh*/) on the Volume."""
    import shutil  # noqa: PLC0415  # the container's stdlib; kept beside its one caller

    os.chdir("/workspace")
    data = Path(f"{MNT}/eval-data") / Path(source).relative_to(DATA)
    shutil.copytree(source, data, dirs_exist_ok=True, ignore=shutil.ignore_patterns("eval", "traces", "*.log"))
    env = {**os.environ, "WEB_RESEARCH_DATA": str(data), "SEEDS": seeds, "EVAL_EXAMPLES": str(examples)}
    started, failed = time.monotonic(), 0
    for label, model in models.items():
        model = _servable(Path(model)) if model.startswith(MNT) else model
        server = _serve(model, data / f"vllm-{label}.log", weight_sync=False)
        try:
            _wait_healthy(server, data / f"vllm-{label}.log")
            left = deadline_s - (time.monotonic() - started)
            command = ["bash", "examples/grpo/environmental/web_research/run.sh", "eval", model, label]
            failed += _committing(subprocess.Popen(command, env=env), left) != 0
        finally:
            server.terminate()
            server.wait()
    volume.commit()
    return failed


def _servable(run_dir: Path) -> str:
    """A run directory's newest complete checkpoint: GRPO saves its weights only as ``checkpoint-<step>``."""
    done = [path.parent for path in run_dir.glob("checkpoint-*/trainer_state.json")]
    if not done:
        raise FileNotFoundError(f"no complete checkpoint under {run_dir}")
    return str(max(done, key=lambda path: int(path.name.split("-")[1])))


def _print_plan(plan: str, rate: float) -> None:
    stages = PLANS[plan]
    total = sum(stage.usd(rate) for stage in stages)
    log.info(f"plan {plan!r} at {rate:.0f} s/step (64 episodes a step); prices from modal.com/pricing, 2026-12-09")
    log.info(f"{'stage':10} {'GPUs':>4} {'steps':>6} {'hours':>6} {'USD':>7}")
    for stage in stages:
        steps = stage.steps or "-"
        log.info(f"{stage.name:10} {stage.gpus:>4} {steps:>6} {stage.hours(rate):>6.2f} {stage.usd(rate):>7.2f}")
    cap = BUDGET_USD / (1 + MARGIN)
    verdict = "fits" if total <= cap else "OVER"
    log.info(
        f"{'total':10} {'':>4} {'':>6} {'':>6} {total:>7.2f}  {verdict} ${BUDGET_USD:.0f} with a {MARGIN:.0%} margin"
    )


DRY_RUN_CHECKS = f"""
set -euo pipefail
cd /workspace
(. {VENV}/server.env && python -c 'import vllm; print("vLLM venv:", vllm.__version__)')
hf download {POLICY_MODEL} --quiet >/dev/null && echo "weights cached on the Volume under {MNT}/hf"
for f in train.jsonl train_pages.jsonl test.jsonl pages.jsonl; do test -s {DATA}/$f || {{ echo "missing {DATA}/$f"; exit 1; }}; done
ls -d {DATA}/fresh*/ >/dev/null 2>&1 && echo "fresh sets: $(ls -d {DATA}/fresh*/ | wc -l)" || echo "no fresh set yet"
python - "$RECIPE_TEXT" <<'PY'
import sys, tempfile
from pathlib import Path
recipe = Path(tempfile.mkdtemp()) / "recipe.yaml"
recipe.write_text(sys.argv[1])
sys.argv = ["environmental.py", str(recipe)]
import transformers.training_args
transformers.training_args.is_torch_bf16_gpu_available = lambda: True  # CPU sandbox; tests/cpu/config does the same
from scripts.training.grpo import environmental as script
from halo.environments.registry import build_environment
args, env_config, *rest = script.parse_script_args(
    script.EnvironmentalGRPOScriptArguments, script.EnvironmentConfig, script.AsyncRolloutConfig,
    script.GRPOConfig, script.ModelArguments, script.ParallelismArguments)
env = build_environment(env_config.environment_type, env_config.to_env_config())
env.verify_backend()
print("recipe parses; environment", env_config.environment_type, "loads its frozen web")
PY
"""


def dry_run(stage: Stage) -> int:
    """Every check short of a GPU, on Modal's CPUs: the image (and vllm_venv.sh's checks) builds, the weights land on
    the Volume, the data is there and the run's recipe parses and loads its environment."""
    recipe = run_recipe(PLANS["full"][1] if stage.gpus == 1 else stage, max(stage.steps, 1))
    prep = modal.App.lookup("halo-web-research-prep", create_if_missing=True)
    with modal.enable_output():
        sandbox = modal.Sandbox.create(
            "bash",
            "-c",
            DRY_RUN_CHECKS,
            image=image,
            env={"RECIPE_TEXT": recipe},
            app=prep,
            volumes={MNT: volume},
            cpu=4,
            memory=16 * 1024,
            timeout=3600,
        )
        for line in sandbox.stdout:
            log.info(line.rstrip("\n"))
        sandbox.wait()
        log.info(sandbox.stderr.read()[-3000:])
    log.info(f"dry run: exit {sandbox.returncode}")
    return sandbox.returncode


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["plan", "smoke", "main", "ablation", "eval", "hard", "eval-hard"])
    parser.add_argument("--plan", choices=sorted(PLANS), default="full")
    parser.add_argument(
        "--sec-per-step", type=float, default=SEC_PER_STEP, help="Smoke's measure; default %(default)s."
    )
    parser.add_argument("--dry-run", action="store_true", help="Check everything on CPU; start no GPU.")
    parser.add_argument("--models", default=None, help="eval: label=model pairs, comma separated (default: the plan).")
    parser.add_argument("--examples", type=int, default=0, help="eval: items per split (0 = all).")
    parser.add_argument("--seeds", default="1 2 3", help="eval: sampling seeds; default %(default)s.")
    args = parser.parse_args()

    _print_plan(args.plan, args.sec_per_step)
    if args.stage == "plan":
        return
    stage = next(s for s in PLANS[args.plan] if s.name == args.stage)
    if args.dry_run:
        raise SystemExit(dry_run(stage))
    deadline_s = 1.25 * stage.hours(args.sec_per_step) * 3600
    log.info(
        f"\nlaunching {stage.name}: about ${stage.usd(args.sec_per_step):.2f}, stops by {deadline_s / 3600:.1f} h"
    )
    with modal.enable_output(), app.run(detach=True):
        if stage.gpus == 2:
            result = grpo.remote(stage.name, run_recipe(stage, stage.steps), deadline_s, stage.init_from)
            log.info(result)
            if result["sec_per_step"]:
                log.info(
                    f"measured {result['sec_per_step']:.0f} s/step; plan with --sec-per-step {result['sec_per_step']:.0f}"
                )
            raise SystemExit(result["returncode"])
        default = {model: POLICY_MODEL if model == "base" else f"{MNT}/checkpoints/{model}" for model in stage.models}
        pairs = dict(pair.split("=", 1) for pair in args.models.split(",")) if args.models else default
        raise SystemExit(evaluate.remote(pairs, args.examples, args.seeds, deadline_s, stage.data))


if __name__ == "__main__":
    main()
