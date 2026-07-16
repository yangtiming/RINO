#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/path/to/projects/rino}"
ENV_NAME="${ENV_NAME:-rino_edge}"
PARTITION="${PARTITION:-general}"
GPU_TYPE="${GPU_TYPE:-A100_80GB}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-120G}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
NODELIST="${NODELIST:-}"

TASK="${TASK:-canny}"
MAX_SAMPLES="${MAX_SAMPLES:-16}"
RUN_NAME="${RUN_NAME:-}"

SRUN_ARGS=(
  --partition "${PARTITION}"
  --gres "gpu:${GPU_TYPE}:${GPUS}"
  --cpus-per-task "${CPUS}"
  --mem "${MEM}"
  --time "${TIME_LIMIT}"
)

if [[ -n "${NODELIST}" ]]; then
  SRUN_ARGS+=(--nodelist "${NODELIST}")
fi

PY_CMD=(
  python rino_edge_eval.py
  --task "${TASK}"
  --max-samples "${MAX_SAMPLES}"
  --skip-existing
)

if [[ -n "${RUN_NAME}" ]]; then
  PY_CMD+=(--run-name "${RUN_NAME}")
fi

if [[ "$#" -gt 0 ]]; then
  PY_CMD+=("$@")
fi

printf -v PY_CMD_STR "%q " "${PY_CMD[@]}"

srun "${SRUN_ARGS[@]}" bash -lc "
  source /path/to/miniconda3/etc/profile.d/conda.sh
  conda activate \"${ENV_NAME}\"
  cd \"${PROJECT_DIR}\"
  source \"${PROJECT_DIR}/scripts/rino_env.sh\"
  ${PY_CMD_STR} \
    --cache-dir \"\${HF_DATASETS_CACHE}\" \
    --output-dir \"\${RINO_OUTPUT_DIR}\" \
    --model-cache-dir \"\${RINO_MODEL_CACHE_DIR}\"
"
