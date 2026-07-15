#!/usr/bin/env bash
# Shard one surface-normal model across N GPUs, then merge per-shard results.
# Invoke from the task root:  cd surface_normals && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/<dataset> (NYUv2 images/+normals/ or DIODE root)}"
PYTHON="${PYTHON:-python}"
BACKEND="${BACKEND:-qwen}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
N_GPUS="${N_GPUS:-8}"
STEPS="${STEPS:-40}"               # normals need more steps than depth for orientation detail
PROMPT="${PROMPT:-evaluate/prompt.txt}"   # per-dataset prompt file; the run records it under OUT/
N_SAMPLES="${N_SAMPLES:-}"         # empty = full set
OUT="${OUT:-output/${BACKEND}_full}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXTRA=()
[ -n "$N_SAMPLES" ] && EXTRA+=(--max-samples "$N_SAMPLES")

common=(--model "$MODEL" --backend "$BACKEND" --data "$DATA_ROOT"
        --steps "$STEPS" --prompt "$PROMPT" --output "$OUT")

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" "${EXTRA[@]}" "$@"
  echo "[launch] DONE -> $OUT/"
  exit 0
fi

# Multi-GPU: one shard per GPU, then a dependent merge.
# NOTE: the axis convention is calibrated by the shard that runs first; all
# shards share OUT/convention.json so they score under one convention.
mkdir -p "$OUT/logs"
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run.py "${common[@]}" \
    --shard-id "$i" --n-shards "$N_GPUS" "${EXTRA[@]}" "$@" \
    > "$OUT/logs/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

"$PYTHON" evaluate/run.py "${common[@]}" --n-shards "$N_GPUS" --merge
echo "[launch] DONE -> $OUT/"
