#!/bin/bash
# Dockerfile.vllm's release server rebuilt as a venv inside the training image, so one Modal container with two GPUs
# runs both ends of environmental GRPO: a Modal container runs one image, and the vLLM image's torch is not the
# trainer's. Each step is the Dockerfile's, and the Dockerfile's build-time checks run at the end (the EFA userspace
# and the gpt-oss plugins are left out: one node, a Qwen model). Run from the root of a Halo checkout.
set -euo pipefail

V=${VLLM_VENV:-/opt/vllm}
# The image's own paths: verify_image.py asserts the patch hook loads from /opt/vllm_patches.
PATCHES=/opt/vllm_patches COMPAT=/opt/nccl_compat NCCL_SO=/opt/halo-nccl/libnccl.so.2
VLLM_VERSION=$(sed -n 's/^ARG VLLM_VERSION=//p' Dockerfile.vllm)
NCCL=$(python3 docker/nccl_pin.py uv.lock)
PY=$V/bin/python

uv venv --python /usr/bin/python3 "$V"
uv pip install --python "$PY" "vllm==$VLLM_VERSION"
uv pip install --python "$PY" --no-deps "nvidia-nccl-cu13==$NCCL"

mkdir -p "$V/halo-build" "$PATCHES" "$(dirname "$NCCL_SO")" "$COMPAT/halo/weight_sync/transport"
cp docker/engine_source_patch.py docker/vllm/patches/patch_vllm_source.py docker/vllm/patches/patch_vllm_qwen4.py \
  docker/vllm/patches/patch_vllm_qsa_order.py docker/vllm/verify_qsa_selection_order.py "$V/halo-build/"
(cd "$V/halo-build" && "$PY" patch_vllm_source.py && "$PY" patch_vllm_qwen4.py && "$PY" patch_vllm_qsa_order.py)

ln -sf "$("$PY" -c "from importlib.metadata import distribution; \
print(distribution('nvidia-nccl-cu13').locate_file('nvidia/nccl/lib/libnccl.so.2'))")" "$NCCL_SO"
touch "$COMPAT/halo/__init__.py" "$COMPAT/halo/weight_sync/__init__.py" "$COMPAT/halo/weight_sync/transport/__init__.py"
echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' \
  >"$COMPAT/halo/weight_sync/transport/nccl_library.py"
cp docker/vllm/patches/vllm_topp_split_guard_patch.py docker/vllm/patches/vllm_layerwise_reload_patch.py \
  docker/vllm/patches/vllm_weight_transfer_reinit_patch.py docker/vllm/patches/vllm_reasoning_forced_end_patch.py \
  docker/vllm/patches/vllm_thinking_budget_completion_patch.py docker/vllm/patches/vllm_image_identity_patch.py \
  docker/vllm/patches/sitecustomize.py "$PATCHES/"

# The server's environment, as the image's ENV lines set it; serve.sh and the checks below read it.
cat >"$V/server.env" <<EOF
export PATH=$V/bin:\$PATH
export PYTHONPATH=$PATCHES:$COMPAT
export VLLM_NCCL_SO_PATH=$NCCL_SO
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export VLLM_SERVER_DEV_MODE=1
EOF

(
  # shellcheck source=/dev/null
  . "$V/server.env"
  "$PY" docker/nccl_pin.py uv.lock --verify
  "$PY" docker/vllm/parity/check.py docker/vllm/parity
  "$PY" docker/vllm/verify_image.py release "$VLLM_VERSION"
  cd docker/vllm/patches && CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 "$PY" verify_topp_split_guard.py
)
rm -rf "$V/halo-build"
uv cache clean >/dev/null 2>&1 || true
