#!/usr/bin/env bash
# Launch Canny-conditioned generation evaluation.
# Invoke from the task root:  cd canny_conditioned_generation && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen-Image-Edit-2511}"
TASK="${TASK:-canny}"                    # canny / hed / lineart
STEPS="${STEPS:-40}"
CFG="${CFG:-4.0}"
MAX_SAMPLES="${MAX_SAMPLES:-}"           # empty = full 5000
N_GPUS="${N_GPUS:-1}"
RUN_NAME="${RUN_NAME:-${TASK}_$(basename "$MODEL_ID")_steps${STEPS}_cfg${CFG}}"
OUT="${OUT:-output}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXTRA=()
[ -n "$MAX_SAMPLES" ] && EXTRA+=(--max-samples "$MAX_SAMPLES")

common=(--task "$TASK" --model-id "$MODEL_ID"
        --num-inference-steps "$STEPS" --true-cfg-scale "$CFG"
        --output-dir "$OUT" --run-name "$RUN_NAME")

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" "${EXTRA[@]}" "$@"
  echo "[launch] DONE -> $OUT/$RUN_NAME/"
  exit 0
fi

# Multi-GPU: split the val set by --start-index / --max-samples per shard.
# ControlNet++ dataset has 5000 val samples.
TOTAL="${TOTAL:-5000}"
CHUNK=$(( (TOTAL + N_GPUS - 1) / N_GPUS ))
mkdir -p "$OUT/logs"
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  START=$(( i * CHUNK ))
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run.py "${common[@]}" \
    --start-index "$START" --max-samples "$CHUNK" "$@" \
    > "$OUT/logs/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[launch] DONE -> $OUT/$RUN_NAME/"
