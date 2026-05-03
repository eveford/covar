#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/sqc/anaconda3/envs/hx_new/bin/python}"
DATASET_NAME="halueval"
INPUT_PATH="data/halueval/general_data.json"
MODEL="${1:-Qwen/Qwen2.5-14B-Instruct}"
SEED="${SEED:-7}"
TOP_K_TRACE="${TOP_K_TRACE:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
REDUCER="${REDUCER:-max}"
INCLUDE_SAMPLING_BASELINES="${INCLUDE_SAMPLING_BASELINES:-false}"
SAMPLING_NUM_SAMPLES="${SAMPLING_NUM_SAMPLES:-4}"
SAMPLING_TEMPERATURE="${SAMPLING_TEMPERATURE:-0.8}"
ALPHA="${ALPHA:-auto}"
BETA="${BETA:-auto}"
MODEL_SLUG="$(printf '%s' "$MODEL" | tr '/:' '__' | tr -cd '[:alnum:]_.-')"
if [[ "$MODEL" == "Qwen/Qwen2.5-14B-Instruct" ]]; then
    MODEL_TAG="qwen25-14b"
elif [[ "$MODEL" == "Qwen/Qwen2.5-7B-Instruct" ]]; then
    MODEL_TAG="qwen25-7b"
elif [[ "$MODEL" == "microsoft/phi-4" ]]; then
    MODEL_TAG="phi4"
elif [[ "$MODEL" == "meta-llama/Llama-3.3-70B-Instruct" ]]; then
    MODEL_TAG="llama33-70b"
else
    MODEL_TAG="$(printf '%s' "$MODEL_SLUG" | cut -c1-24)"
fi
if [[ "$REDUCER" == "max" ]]; then
    REDUCER_TAG="mx"
elif [[ "$REDUCER" == "mean" ]]; then
    REDUCER_TAG="mn"
else
    REDUCER_TAG="sm"
fi
RUN_STEM="heg_${MODEL_TAG}_s${SEED}_k${TOP_K_TRACE}_${REDUCER_TAG}"
if [[ "$INCLUDE_SAMPLING_BASELINES" == "true" ]]; then
    RUN_STEM="${RUN_STEM}_sp"
fi
if [[ "${ALPHA}" != "auto" || "${BETA}" != "auto" ]]; then
    RUN_STEM="${RUN_STEM}_a${ALPHA}_b${BETA}"
fi
OUTPUT_DIR="${2:-outputs/${RUN_STEM}}"
LOG_DIR="${REPO_ROOT}/logs"
LOG_PATH="${LOG_DIR}/${RUN_STEM}_gpu1.log"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

if [[ -e "$LOG_PATH" ]]; then
    echo "log path already exists: $LOG_PATH" >&2
    echo "Set a different OUTPUT_DIR argument or adjust SEED/TOP_K_TRACE/REDUCER/etc." >&2
    exit 1
fi

if [[ -e "${OUTPUT_DIR}/metrics.json" || -e "${OUTPUT_DIR}/records.jsonl" ]]; then
    echo "output directory already contains benchmark results: $OUTPUT_DIR" >&2
    echo "Pass a different OUTPUT_DIR as the second argument if you want a separate run." >&2
    exit 1
fi

echo "repo: $REPO_ROOT"
echo "python: $PYTHON_BIN"
echo "model: $MODEL"
echo "dataset: $DATASET_NAME"
echo "input_path: $INPUT_PATH"
echo "seed: $SEED"
echo "top_k_trace: $TOP_K_TRACE"
echo "max_new_tokens: $MAX_NEW_TOKENS"
echo "reducer: $REDUCER"
echo "include_sampling_baselines: $INCLUDE_SAMPLING_BASELINES"
echo "sampling_num_samples: $SAMPLING_NUM_SAMPLES"
echo "sampling_temperature: $SAMPLING_TEMPERATURE"
echo "alpha: $ALPHA"
echo "beta: $BETA"
echo "output_dir: $OUTPUT_DIR"
echo "log: $LOG_PATH"

nohup env CUDA_VISIBLE_DEVICES=1 PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" - <<PY >"$LOG_PATH" 2>&1 &
from covar.smoke import run_smoke_benchmark

alpha = None if "${ALPHA}" == "auto" else float("${ALPHA}")
beta = None if "${BETA}" == "auto" else float("${BETA}")
include_sampling_baselines = "${INCLUDE_SAMPLING_BASELINES}".lower() == "true"

summary = run_smoke_benchmark(
    model_name="${MODEL}",
    dataset_name="${DATASET_NAME}",
    input_path="${INPUT_PATH}",
    output_dir="${OUTPUT_DIR}",
    limit=None,
    max_new_tokens=${MAX_NEW_TOKENS},
    top_k_trace=${TOP_K_TRACE},
    reducer="${REDUCER}",
    include_sampling_baselines=include_sampling_baselines,
    sampling_num_samples=${SAMPLING_NUM_SAMPLES},
    sampling_temperature=${SAMPLING_TEMPERATURE},
    seed=${SEED},
    alpha=alpha,
    beta=beta,
)

print(summary)
PY

PID=$!
echo "started pid=$PID"
echo "$PID" > "${OUTPUT_DIR}/run.pid"
echo "$LOG_PATH" > "${OUTPUT_DIR}/run.log"
echo "tail -f $LOG_PATH"
