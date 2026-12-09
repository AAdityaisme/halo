"""Modal jobs of the web-research run: LoRA SFT on the kept teacher traces and a vLLM server for the eval and demo,
one H100 each. This checkout replaces the image's Halo at /workspace, so the jobs run this branch's environment.
Set MODAL_IMAGE_BUILDER_VERSION=2025.06 (human-docs/modal.md); run.sh's sft-modal and serve-modal steps call it."""

import os
import subprocess
from pathlib import Path

import modal

HALO_RELEASE = "1.3.1"
SFT_RECIPE = "examples/sft/qwen3/qwen3-4b-web-research-traces-lora.yaml"
SERVED_MODEL = os.environ.get("SERVED_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
_CHECKOUT_IGNORE = [".git", "checkpoints", "**/__pycache__", "data/web-research/eval", "data/web-research/traces"]

app = modal.App("halo-web-research")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

train_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_RELEASE}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_RELEASE}'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(".", "/workspace", ignore=_CHECKOUT_IGNORE)
)

serve_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_RELEASE}")
    .entrypoint([])
    .env({"SERVED_MODEL": SERVED_MODEL, "HF_HOME": "/mnt/halo/hf"})
)


@app.function(
    image=train_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def sft(hub_model_id: str | None = None) -> int:
    """Trains the adapter, merges it into the base and pushes the merged model, which vLLM serves as is."""
    import whitehalo as wh  # noqa: PLC0415  # installed in the Modal image only

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    adapter_dir = "/mnt/halo/checkpoints/qwen3-4b-web-research-sft"
    result = wh.sft(wh.example(SFT_RECIPE), overrides=[wh.override("output_dir", adapter_dir)])
    if result.returncode == 0:
        merged = f"{adapter_dir}-merged"
        subprocess.run(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                adapter_dir,
                "--output_dir",
                merged,
            ],
            check=True,
        )
        if hub_model_id:
            subprocess.run(["hf", "upload", hub_model_id, merged, "--private"], check=True)
    volume.commit()
    return result.returncode


@app.function(
    image=serve_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=10 * 60,
    timeout=3600,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=20 * 60)
def serve() -> None:
    """``SERVED_MODEL`` behind an OpenAI-compatible endpoint with Qwen3's tool-call parser."""
    subprocess.Popen(
        [
            "vllm",
            "serve",
            os.environ["SERVED_MODEL"],
            "--port",
            "8000",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--max-model-len",
            "32768",
        ]
    )


@app.local_entrypoint()
def main(hub_model_id: str | None = None) -> None:
    raise SystemExit(sft.remote(hub_model_id))
