#!/usr/bin/env bash
# Launch depth-conditioned generation evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
BACKEND="${BACKEND:-qwen}"
STEPS="${STEPS:-28}"
CFG="${CFG:-4.0}"
MAX_SAMPLES="${MAX_SAMPLES:-96}"
N_GPUS="${N_GPUS:-1}"
RUN_NAME="${RUN_NAME:-depth_${BACKEND}_steps${STEPS}_cfg${CFG}}"
OUTPUT="${OUTPUT:-output}"
RESOLUTION="${RESOLUTION:-512}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"

if [ -n "${HF_HOME:-}" ]; then export HF_HOME; fi
export HF_XET_HIGH_PERFORMANCE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

offload_flag=()
if [ "$CPU_OFFLOAD" = "1" ]; then
  offload_flag=(--cpu-offload)
fi

if [ "$N_GPUS" -le 1 ]; then
  "$PY" evaluate/run.py --model "$MODEL" --backend "$BACKEND" \
    --steps "$STEPS" --cfg "$CFG" --max-samples "$MAX_SAMPLES" \
    --run-name "$RUN_NAME" --output "$OUTPUT" --resolution "$RESOLUTION" \
    --save-inputs "${offload_flag[@]}" "$@"
  exit 0
fi

mkdir -p "$OUTPUT"
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PY" evaluate/run.py \
    --model "$MODEL" --backend "$BACKEND" \
    --steps "$STEPS" --cfg "$CFG" --max-samples "$MAX_SAMPLES" \
    --run-name "$RUN_NAME" --output "$OUTPUT" --resolution "$RESOLUTION" \
    --shard-id "$i" --n-shards "$N_GPUS" --save-inputs "${offload_flag[@]}" "$@" \
    > "$OUTPUT/${RUN_NAME}_shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

"$PY" ../controllable_generation/evaluate/merge.py "$OUTPUT/$RUN_NAME"
