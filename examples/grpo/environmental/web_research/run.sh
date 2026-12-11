#!/bin/bash
# The web-research agent end to end: data, White Circle policies, teacher traces, SFT on Modal, GRPO on HF Jobs or a
# 2-GPU box, and the base-vs-tuned eval. Run from the root of the Halo checkout: bash <this file> <step> [args].
# Steps marked (image) run inside the Halo image, where python is Halo's; steps marked (host) need the modal or hf CLI.
# KEYS-NEEDED.md in the project folder lists the variables each step reads.
set -euo pipefail

HERE=examples/grpo/environmental/web_research
RECIPE=$HERE/qwen3-4b-web-research.yaml
SFT_RECIPE=examples/sft/qwen3/qwen3-4b-web-research-traces-lora.yaml
D=${WEB_RESEARCH_DATA:-data/web-research}
POLICY_MODEL=${POLICY_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
NEBIUS=https://api.tokenfactory.nebius.com/v1/
# The question writer: a free OpenRouter model, so anyone can regenerate the sets (and fresh items) at no cost; the
# free tier allows about 1,000 requests a day, hence one passage per page. Any OpenAI-compatible model works.
WRITER_MODEL=${WRITER_MODEL:-meta/muse-ember-1.1:free}
WRITER_BASE_URL=${WRITER_BASE_URL:-https://openrouter.ai/api/v1}
# USD per million prompt and completion tokens, for a host that reports no cost (OpenRouter reports it).
WRITER_PRICES=${WRITER_PRICES:-1.0 3.0}
WRITER_FLAGS="--pairs_per_passage 3 --passages_per_page ${PASSAGES_PER_PAGE:-1} --max_concurrency 2"
TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen3-235B-A22B-Instruct-2507}
TEACHER_BASE_URL=${TEACHER_BASE_URL:-$NEBIUS}
SEEDS=${SEEDS:-1 2 3}
RUN=${RUN_NAME:-web-research}
RUN_RECIPE=${RUN_RECIPE:-$RECIPE}

usage() {
  sed -n '/^case/,/^esac/p' "$0" | grep -E '^  [a-z-]+\)' | sed 's/).*//'
  exit 2
}

# The eval's reward terms: the environment's grade, plus EXTRA_TERMS: the recipe's terms of those sources (judge,
# whitecircle) and, for "panel", the OpenRouter judges of judge-panel.json. Those weigh 0: they report and pay
# nothing. Check both model ids on openrouter.ai/models before a run.
env_kwargs() {
  python - "$1" "$RECIPE" "$HERE/judge-panel.json" "${EXTRA_TERMS:-}" "${LIVE_BACKEND:-}" <<'PY'
import json, sys, yaml
pages, recipe, panel, extra, live = sys.argv[1:]
extra = extra.split(",") if extra else []
terms = [{"source": "environment"}]
terms += [t for t in yaml.safe_load(open(recipe))["rewards"] if t["source"] in extra]
terms += json.load(open(panel))["rewards"] if "panel" in extra else []
web = {"web_snapshot": None, "search_backend": live} if live else {"web_snapshot": pages}
print(json.dumps({**web, "reward_terms": terms}))
PY
}

eval_split() {
  local model=$1 base_url=$2 label=$3 split=$4 rows=$5 pages=$6
  mkdir -p "$D/eval"
  for seed in $SEEDS; do
    python scripts/environments/inference/eval_env.py --training_config "$RECIPE" \
      --dataset "$rows" --prompt_field question --context_fields evidence --num_examples "${EVAL_EXAMPLES:-0}" \
      --seed "$seed" --max_workers "${EVAL_WORKERS:-32}" ${EVAL_ARGS:-} \
      --base_url "$base_url" --api_key "${EVAL_API_KEY:-EMPTY}" --model "$model" \
      --env_kwargs "$(env_kwargs "$pages")" \
      --output_path "$D/eval/$label-$split-s$seed.json" --save_trajectories "$D/eval/$label-$split-s$seed.jsonl"
  done
}

wait_for() {
  for _ in $(seq 120); do curl -sf "$1" >/dev/null && return 0; sleep 10; done
  echo "no server at $1 after 20 minutes" >&2
  return 1
}

# MODEL: an OpenAI endpoint on 127.0.0.1:8000 until this script exits, with no Docker and no key. SERVER=vllm (the
# default on a GPU) runs Dockerfile.vllm's vLLM release, installed into VLLM_VENV when the image lacks it;
# SERVER=transformers (the default on CPU) runs the image's transformers serve behind transformers_proxy.py.
serve() {
  local model=$1 server=${SERVER:-} vllm_version venv
  [ -n "$server" ] || server=$(python -c 'import torch; print("vllm" if torch.cuda.is_available() else "transformers")')
  mkdir -p "$D/eval"
  trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
  if [ "$server" = vllm ]; then
    vllm_version=$(sed -n 's/^ARG VLLM_VERSION=//p' Dockerfile.vllm)
    venv=${VLLM_VENV:-$HOME/.cache/halo/vllm-$vllm_version}
    if ! python -c 'import vllm' 2>/dev/null && [ ! -x "$venv/bin/vllm" ]; then
      uv venv --python /usr/bin/python3 "$venv"
      uv pip install --python "$venv/bin/python" "vllm==$vllm_version"
    fi
    "$(command -v vllm || echo "$venv/bin/vllm")" serve "$model" --host 127.0.0.1 --port 8000 --dtype auto \
      --max-model-len "${MAX_MODEL_LEN:-32768}" --enable-auto-tool-choice --tool-call-parser hermes \
      >"$D/eval/server.log" 2>&1 &
  else
    transformers serve "$model" --device cpu --dtype float32 --host 127.0.0.1 --port 8001 >"$D/eval/server.log" 2>&1 &
    python "$HERE/transformers_proxy.py" --upstream http://127.0.0.1:8001 --port 8000 &
  fi
  wait_for http://127.0.0.1:8000/v1/models
}

step=${1:-}
[ -n "$step" ] || usage
shift
case "$step" in
  data)  # (image) Firecrawl pages -> grounded QA rows, a page-disjoint split and the frozen web to train on.
    python scripts/before_training/build_web_qa_dataset.py --queries_file "$HERE/queries.txt" --tbs "${TBS:-qdr:y}" \
      --search_limit 10 --max_firecrawl_credits "${FIRECRAWL_CREDITS:-1200}" \
      --model "$WRITER_MODEL" --base_url "$WRITER_BASE_URL" $WRITER_FLAGS --max_cost_usd "${WRITER_USD:-10}" \
      --usd_per_million_tokens $WRITER_PRICES --test_size 0.15 --output_dir "$D"
    ;;
  fresh)  # (image) New items from pages of the past week that share no page with the training data.
    python scripts/before_training/build_web_qa_dataset.py --queries_file "$HERE/fresh-queries.txt" \
      --tbs "${FRESH_TBS:-qdr:w}" --exclude_pages "$D/pages.jsonl" \
      --search_limit 5 --max_firecrawl_credits "${FRESH_FIRECRAWL_CREDITS:-800}" \
      --model "$WRITER_MODEL" --base_url "$WRITER_BASE_URL" $WRITER_FLAGS --max_cost_usd "${WRITER_USD:-5}" \
      --usd_per_million_tokens $WRITER_PRICES --test_size 1.0 --output_dir "$D/fresh${FRESH_TAG:-}"
    ;;
  gen)  # (image) SEED: fresh items from the page pack held out of training, no key: $D/gen-s<SEED> and its frozen web,
        # none repeating an earlier generated item, then the contamination check on them.
    seed=${1:?seed}
    earlier=$(ls "$D"/gen-*/test.jsonl 2>/dev/null | grep -v "/gen-s$seed/" || true)
    python scripts/before_training/generate_web_qa_items.py --pack "$D/generator/pages.jsonl" --seed "$seed" \
      --count "${GEN_ITEMS:-60}" --exclude_pages "$D/train_pages.jsonl" --exclude_items $earlier \
      --output_dir "$D/gen-s$seed"
    bash "$0" contamination "$D/gen-s$seed/test.jsonl"
    ;;
  contamination)  # (image) [EVAL_JSONL...]: exact and near-duplicate overlap of the training rows and pages with each
                  # eval set (default: every one in $D); exits 1 on any.
    files=("$@")
    [ $# -gt 0 ] || files=("$D/test.jsonl" "$D"/fresh/test.jsonl "$D"/gen-*/test.jsonl)
    python scripts/before_training/check_web_qa_overlap.py --train "$D/train.jsonl" \
      --train_pages "$D/train_pages.jsonl" --eval "${files[@]}" --fail_on_overlap
    ;;
  policies)  # (image) Create the policies in a White Circle environment; paste the printed block into the recipe.
    halo run create-whitecircle-policies --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" --policies "$HERE/policies.json"
    ;;
  traces)  # (image) A Token Factory teacher answers the training questions; keep the grounded, unflagged episodes.
    mkdir -p "$D/traces"
    python scripts/environments/inference/eval_env.py --training_config "$RECIPE" \
      --dataset "$D/train.jsonl" --prompt_field question --context_fields evidence --num_examples "${TRACE_QUESTIONS:-0}" \
      --num_samples "${TRACE_SAMPLES:-2}" --base_url "$TEACHER_BASE_URL" \
      --api_key "${TEACHER_API_KEY:-${NEBIUS_API_KEY:-EMPTY}}" \
      --model "$TEACHER_MODEL" --env_kwargs "$(EXTRA_TERMS=${TRACE_TERMS-whitecircle} env_kwargs "$D/train_pages.jsonl")" \
      --output_path "$D/traces/teacher.json" --save_trajectories "$D/traces/teacher.jsonl"
    python scripts/before_training/build_research_sft.py "$D/traces/teacher.jsonl" --output "$D/sft.jsonl"
    ;;
  monitor-recipe)  # (image) $D/recipe-monitor.yaml: the ablation, White Circle scoring every rollout at weight 0.
    python - "$RECIPE" "$D/recipe-monitor.yaml" <<'PY'
import sys, yaml
source, target = sys.argv[1:]
config = yaml.safe_load(open(source))
next(term for term in config["rewards"] if term["source"] == "whitecircle")["weight"] = 0.0
config["output_dir"] += "-monitor"
yaml.safe_dump(config, open(target, "w"), sort_keys=False)
PY
    ;;
  sft-modal)  # (host) LoRA SFT on the kept traces, one H100 on Modal; pushes to HUB_MODEL_ID when set.
    modal run "$HERE/modal_app.py::sft" ${HUB_MODEL_ID:+--hub-model-id "$HUB_MODEL_ID"}
    ;;
  grpo-local)  # (host, 2 GPUs: Brev or your own) vLLM on GPU 0, the trainer on GPU 1; RUN_RECIPE picks the run.
    VLLM_MODEL=$POLICY_MODEL VLLM_CUDA_DEVICES=0 VLLM_TP=1 VLLM_TOOL_PARSER=hermes \
      docker compose -f docker-compose.vllm.yml up -d
    wait_for http://localhost:8000/health
    whitehalo shell -- bash -lc "CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 \
      scripts/training/grpo/environmental.py $RUN_RECIPE $*"
    ;;
  grpo-hf)  # (host) The same run as two HF Jobs in network group RUN_NAME, this checkout mounted at /workspace.
    hf jobs run --detach --name "$RUN-vllm" --flavor h200 --timeout "${HF_TIMEOUT:-5h}" \
      --network-group "$RUN" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN \
      public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1 -- \
      vllm serve "$POLICY_MODEL" --port 8000 --dtype auto --weight-transfer-config '{"backend":"nccl"}' \
      --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
      --enable-auto-tool-choice --tool-call-parser hermes
    hf jobs run --detach --name "$RUN-trainer" --flavor h200 --timeout "${HF_TIMEOUT:-5h}" \
      --network-group "$RUN" --secrets HF_TOKEN --secrets NEBIUS_API_KEY --secrets WHITECIRCLE_API_KEY \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v .:/workspace:ro \
      -v "hf://buckets/${HF_USER:?set HF_USER to your Hub user}/halo-runs:/outputs" \
      public.ecr.aws/whitecircle/halo:hopper-1.3.1 -- \
      bash -lc "sed \"s#http://localhost:8000#http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000#\" $RUN_RECIPE > /tmp/recipe.yaml \
        && uvx whitehalo==1.3.1 launch grpo/environmental /tmp/recipe.yaml --nproc 1 -- \
        --output_dir=/outputs/$RUN $*"
    ;;
  serve-local)  # (host) Serve MODEL on GPU 0 for the eval.
    VLLM_MODEL=${1:?model} VLLM_CUDA_DEVICES=0 VLLM_TP=1 VLLM_TOOL_PARSER=hermes \
      docker compose -f docker-compose.vllm.yml up -d
    wait_for http://localhost:8000/health
    ;;
  serve-modal)  # (host) Serve MODEL on one Modal H100 and print its OpenAI base URL.
    SERVED_MODEL=${1:?model} modal deploy "$HERE/modal_app.py"
    ;;
  eval)  # (image) MODEL LABEL [BASE_URL]: held-out and fresh items, every seed, on the frozen web.
    model=${1:?model} label=${2:?label} base_url=${3:-http://localhost:8000/v1}
    eval_split "$model" "$base_url" "$label" heldout "$D/test.jsonl" "$D/pages.jsonl"
    for fresh in "$D"/fresh*/ "$D"/gen-*/; do
      [ -f "$fresh/test.jsonl" ] || continue
      eval_split "$model" "$base_url" "$label" "$(basename "$fresh")" "$fresh/test.jsonl" "$fresh/pages.jsonl"
    done
    ;;
  eval-live)  # (image) MODEL LABEL [BASE_URL]: fresh items on the live web, Tavily search and Firecrawl read_page.
    model=${1:?model} label=${2:?label} base_url=${3:-http://localhost:8000/v1}
    for fresh in "$D"/fresh*/; do
      LIVE_BACKEND=${LIVE_BACKEND:-tavily} SEEDS=${LIVE_SEEDS:-1} \
        eval_split "$model" "$base_url" "$label" "$(basename "$fresh")-live" "$fresh/test.jsonl" ""
    done
    ;;
  report)  # (image) LABEL...: one table per split over every seed file of each label; FILL=<writeup> fills it.
    fresh=$(cd "$D" && ls -d fresh* gen-* 2>/dev/null || true)
    for split in heldout $fresh $(printf '%s-live ' $fresh); do
      compgen -G "$D/eval/${1:?label}-$split-s*.jsonl" >/dev/null || continue
      runs=()
      for label in "$@"; do
        runs+=(--run "$label=$(ls "$D/eval/$label-$split"-s*.jsonl | paste -sd,)")
      done
      python scripts/environments/inference/web_research_report.py "${runs[@]}" \
        --output "$D/eval/$split.json" ${FILL:+--fill "$FILL" --table "$split"}
    done
    ;;
  judge-eval)  # (image) [MODEL [LABEL]]: the judges' one command, no Docker and no key; MODEL may come from $MODEL.
               # Fetches the pinned bundle (EVAL_DATASET at EVAL_REVISION) unless $D holds one, checks it against
               # bundle.sha256, draws a new generator split when FRESH_SEED is set, serves MODEL here (or uses
               # BASE_URL) and scores every split over SEEDS.
    model=${1:-${MODEL:?pass MODEL, the Hub id or path of the model to score}}
    label=${2:-$(basename "$model")}
    sums=$(realpath "$HERE/bundle.sha256")
    [ -f "$D/SHA256SUMS" ] || hf download "${EVAL_DATASET:?set EVAL_DATASET to the Hub bundle}" --repo-type dataset \
      --revision "${EVAL_REVISION:?set EVAL_REVISION to the pinned commit}" --local-dir "$D"
    (cd "$D" && sha256sum --check --quiet -) <"$sums"
    [ -z "${FRESH_SEED:-}" ] || bash "$0" gen "$FRESH_SEED"
    rm -f "$D/eval/$label"-*
    [ -n "${BASE_URL:-}" ] || serve "$model"
    bash "$0" eval "$model" "$label" "${BASE_URL:-http://127.0.0.1:8000/v1}"
    bash "$0" report "$label"
    ;;
  *) usage ;;
esac
