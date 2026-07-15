#!/usr/bin/env bash
# Launch one controllable generation run. Mirrors the task launchers used by
# depth_estimation/surface_normals/semantic_segmentation.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
BACKEND="${BACKEND:-qwen}"
TASK="${TASK:-depth}"
STEPS="${STEPS:-28}"
CFG="${CFG:-4.0}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"
N_GPUS="${N_GPUS:-1}"
RUN_NAME="${RUN_NAME:-${TASK}_${BACKEND}_steps${STEPS}_cfg${CFG}}"
OUTPUT="${OUTPUT:-output}"
RESOLUTION="${RESOLUTION:-512}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

offload_flag=()
if [ "$CPU_OFFLOAD" = "1" ]; then
  offload_flag=(--cpu-offload)
fi

if [ "$N_GPUS" -le 1 ]; then
  "$PY" evaluate/run.py --task "$TASK" --model "$MODEL" --backend "$BACKEND" \
    --steps "$STEPS" --cfg "$CFG" --max-samples "$MAX_SAMPLES" \
    --run-name "$RUN_NAME" --output "$OUTPUT" --resolution "$RESOLUTION" \
    --save-inputs "${offload_flag[@]}" "$@"
  exit 0
fi

pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PY" evaluate/run.py \
    --task "$TASK" --model "$MODEL" --backend "$BACKEND" \
    --steps "$STEPS" --cfg "$CFG" --max-samples "$MAX_SAMPLES" \
    --run-name "$RUN_NAME" --output "$OUTPUT" --resolution "$RESOLUTION" \
    --shard-id "$i" --n-shards "$N_GPUS" --save-inputs "${offload_flag[@]}" "$@" \
    > "output/${RUN_NAME}_shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

"$PY" evaluate/merge.py "$OUTPUT/$RUN_NAME"
