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
# The hard split and its Hub bundle: the headline task, and what judge-eval scores.
HARD=${WEB_RESEARCH_HARD:-$D/hard}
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
  local pid=${2:-}
  for _ in $(seq 120); do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "server exited before $1 was ready" >&2
      return 1
    fi
    curl -sf "$1" >/dev/null && return 0
    sleep 10
  done
  echo "no server at $1 after 20 minutes" >&2
  return 1
}

phase_time() {
  printf 'judge phase %s %ss\n' "$1" "$((SECONDS - $2))"
}

# MODEL: an OpenAI endpoint on 127.0.0.1:8000 until this script exits, with no Docker and no key. SERVER=vllm (the
# default on a GPU) runs Dockerfile.vllm's vLLM release, installed into VLLM_VENV when the image lacks it;
# SERVER=transformers (the default on CPU) runs the image's transformers serve behind transformers_proxy.py.
serve() {
  local model=$1 server=${SERVER:-} vllm_version venv started=$SECONDS
  [ -n "$server" ] || server=$(python -c 'import torch; print("vllm" if torch.cuda.is_available() else "transformers")')
  mkdir -p "$D/eval"
  trap 'kill $(jobs -p) 2>/dev/null || true; wait' EXIT
  if [ "$server" = vllm ]; then
    vllm_version=$(sed -n 's/^ARG VLLM_VERSION=//p' Dockerfile.vllm)
    venv=${VLLM_VENV:-$HOME/.cache/halo/vllm-$vllm_version}
    if ! python -c 'import vllm' 2>/dev/null && [ ! -x "$venv/bin/vllm" ]; then
      uv venv --python /usr/bin/python3 "$venv"
      uv pip install --python "$venv/bin/python" "vllm==$vllm_version"
    fi
    phase_time install "$started"
    started=$SECONDS
    "$(command -v vllm || echo "$venv/bin/vllm")" serve "$model" --host 127.0.0.1 --port 8000 --dtype auto \
      --max-model-len "${MAX_MODEL_LEN:-32768}" --enable-auto-tool-choice --tool-call-parser hermes \
      >"$D/eval/server.log" 2>&1 &
  else
    transformers serve "$model" --device cpu --dtype float32 --host 127.0.0.1 --port 8001 >"$D/eval/server.log" 2>&1 &
    python "$HERE/transformers_proxy.py" --upstream http://127.0.0.1:8001 --port 8000 &
  fi
  if ! wait_for http://127.0.0.1:8000/v1/models "$!"; then
    tail -n 60 "$D/eval/server.log" >&2
    return 1
  fi
  phase_time serve "$started"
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
  rft-sample)  # (image) MODEL TRAIN_ROWS: sample 8 times per hard training item with the judge scaffold.
    model=${1:?model} rows=${2:?training rows}
    SEEDS=7
    EVAL_ARGS="--temperature ${RFT_TEMPERATURE:-1.0} --num_samples 8 --id_field question"
    serve "$model"
    eval_split "$model" http://127.0.0.1:8000/v1 rft train "$rows" "$D/train_pages.jsonl"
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
  report)  # (image) LABEL...: one table per split over every seed file of each label, written to
           # $D/eval/<labels joined by +>-<split>.json; FILL=<writeup> fills it.
    tag=$(IFS=+; echo "$*")
    fresh=$(cd "$D" && ls -d fresh* gen-* 2>/dev/null || true)
    for split in heldout $fresh $(printf '%s-live ' $fresh); do
      compgen -G "$D/eval/${1:?label}-$split-s*.jsonl" >/dev/null || continue
      runs=()
      for label in "$@"; do
        runs+=(--run "$label=$(ls "$D/eval/$label-$split"-s*.jsonl | paste -sd,)")
      done
      python scripts/environments/inference/web_research_report.py "${runs[@]}" \
        --output "$D/eval/$tag-$split.json" ${FILL:+--fill "$FILL" --table "$split"}
    done
    ;;
  hard-gen)  # (image) SEED: fresh hard items from the bundle's release pack with no key and no network, in
             # $HARD/gen-s<SEED>, sharing no release, question or gold span with either training stage or the
             # held-out and fresh sets; the contamination check then fails the step on any overlap.
    out=$HARD/gen-s${1:?seed}
    rm -rf "$out" "$out.build"
    python scripts/before_training/build_hard_web_qa.py --pack "$HARD/pack.jsonl" --spec "$HERE/hard-series.json" \
      --splits fresh --seed "$1" --count 0 0 "${GEN_ITEMS:-300}" --background "fresh=$HARD/background/fresh.jsonl" \
      --avoid "$HARD/train.jsonl" "$HARD/stage1/train.jsonl" "$HARD/test.jsonl" "$HARD/fresh/test.jsonl" \
      --avoid_pages "$HARD/train_pages.jsonl" "$HARD/stage1/train_pages.jsonl" --output_dir "$out.build" \
      ${GEN_WORKERS:+--workers "$GEN_WORKERS"}
    mv "$out.build/fresh" "$out" && mv "$out.build/report.json" "$out/" && rmdir "$out.build"
    python scripts/before_training/check_hard_web_qa_overlap.py --data "$HARD" "$HARD/stage1" --eval "$out/test.jsonl" \
      --fail_on_overlap >"$out/contamination.jsonl"
    head -n1 "$out/contamination.jsonl"
    ;;
  hard-bundle)  # (image) OUT STAGE1: the Hub bundle judge-eval pins: $HARD's splits, webs and pack, stage 1's training
                # rows and web (STAGE1: the data/web-research it trained on), stage 1's fresh web as the generator's
                # background, the dataset card, the contamination check and SHA256SUMS (hard-bundle.sha256 copies it).
    out=${1:?output dir} stage1=${2:?stage-1 data dir}
    mkdir -p "$out/fresh" "$out/stage1" "$out/background"
    for f in pack.jsonl pack-sources.json report.json train.jsonl train_pages.jsonl test.jsonl pages.jsonl \
      fresh/test.jsonl fresh/pages.jsonl; do cp "$HARD/$f" "$out/$f"; done
    cp "$stage1/train.jsonl" "$stage1/train_pages.jsonl" "$out/stage1/"
    cp "$stage1/fresh/pages.jsonl" "$out/background/fresh.jsonl"
    cp "$HERE/hard-dataset-card.md" "$out/README.md"
    python scripts/before_training/check_hard_web_qa_overlap.py --data "$out" "$out/stage1" \
      --eval "$out/test.jsonl" "$out/fresh/test.jsonl" --fail_on_overlap >"$out/contamination.jsonl"
    (cd "$out" && find . -type f -name '*.json*' | sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum) >"$out/SHA256SUMS"
    grep -v '^ ' "$out/contamination.jsonl"
    ;;
  shortcut-audit)  # (image) [FLAGS]: no key; does a scripted shortcut solve $D's frozen split? Serves MODEL (default
                   # the base policy) with vLLM unless BASE_URL is set, plays base, no-tools, constant, forced-read and
                   # gold-read controls at the recipe's turn and token caps, writes $D/shortcut-audit.{json,md}.
    model=${MODEL:-$POLICY_MODEL}
    [ -n "${BASE_URL:-}" ] || serve "$model"
    python -m scripts.environments.inference.shortcut_audit --env_type web_research \
      --dataset "$D/test.jsonl" --prompt_field question --context_fields evidence source_url \
      --env_kwargs "$(env_kwargs "$D/pages.jsonl")" --model "$model" \
      --max_turns 6 --max_tokens 2048 --num_examples 0 --label "$(basename "$D")" \
      --base_url "${BASE_URL:-http://127.0.0.1:8000/v1}" --output "$D/shortcut-audit" "$@"
    ;;
  judge-eval)  # (image) [--seed N]... [--fresh-seed N] [MODEL [LABEL]]: the judges' one command, no Docker and no
               # key; MODEL (a Hub id or path) may come from $MODEL. Fetches the hard split's bundle (EVAL_DATASET at
               # EVAL_REVISION) into $HARD unless it holds one, checks it against hard-bundle.sha256, draws fresh
               # items with hard-gen for --fresh-seed (or FRESH_SEED), serves MODEL with vLLM here unless
               # VLLM_SERVER_URL (http://host:port) or BASE_URL (its /v1 address) names a running server, and scores
               # held-out, fresh and gen-s* greedily (EVAL_ARGS overrides) at each --seed (default SEEDS): per-item
               # trajectories in $HARD/eval/<label>-<split>-s<seed>.jsonl, summaries $HARD/eval/<label>-<split>.json.
    seeds=""
    while [ $# -gt 0 ]; do
      case $1 in
        --seed) seeds+=" ${2:?--seed N}"; shift 2 ;;
        --fresh-seed) FRESH_SEED=${2:?--fresh-seed N}; shift 2 ;;
        *) break ;;
      esac
    done
    model=${1:-${MODEL:?pass MODEL, the Hub id or path of the model to score}}
    label=${2:-$(basename "$model")}
    started=$SECONDS
    sums=$(realpath "$HERE/hard-bundle.sha256")
    [ -f "$HARD/SHA256SUMS" ] || hf download "${EVAL_DATASET:-Aadir88/halo-web-research-hard}" \
      --repo-type dataset --revision "${EVAL_REVISION:?set EVAL_REVISION to the pinned commit}" --local-dir "$HARD"
    (cd "$HARD" && sha256sum --check --quiet -) <"$sums"
    export WEB_RESEARCH_DATA=$HARD WEB_RESEARCH_HARD=$HARD SEEDS=${seeds:-$SEEDS}
    export EVAL_ARGS=${EVAL_ARGS:---temperature 0}
    D=$HARD
    phase_time bundle "$started"
    started=$SECONDS
    [ -z "${FRESH_SEED:-}" ] || bash "$0" hard-gen "$FRESH_SEED"
    phase_time generate "$started"
    rm -f "$D/eval/$label"-*
    if [ -z "${BASE_URL:-}" ] && [ -n "${VLLM_SERVER_URL:-}" ]; then
      BASE_URL=${VLLM_SERVER_URL%/}
      BASE_URL=${BASE_URL%/v1}/v1
    fi
    [ -n "${BASE_URL:-}" ] || serve "$model"
    started=$SECONDS
    bash "$0" eval "$model" "$label" "${BASE_URL:-http://127.0.0.1:8000/v1}"
    phase_time eval "$started"
    started=$SECONDS
    bash "$0" report "$label"
    phase_time report "$started"
    ;;
  *) usage ;;
esac
