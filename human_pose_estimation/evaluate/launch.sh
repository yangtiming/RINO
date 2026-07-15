#!/usr/bin/env bash
# Shard one pose model across N GPUs, then merge per-shard results.
# Invoke from the task root:  cd human_pose_estimation && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/coco (with val2017/ + annotations/person_keypoints_val2017.json)}"
PYTHON="${PYTHON:-python}"
BACKEND="${BACKEND:-longcat}"                  # longcat localises best; qwen/firered also work
MODEL="${MODEL:-meituan-longcat/LongCat-Image-Edit}"
N_GPUS="${N_GPUS:-8}"
STEPS="${STEPS:-50}"                           # LongCat default; Qwen/FireRed use 40
CFG="${CFG:-4.5}"                              # LongCat default; Qwen/FireRed use 4.0
PROMPT="${PROMPT:-evaluate/prompt.txt}"
N_SAMPLES="${N_SAMPLES:-}"                      # empty = full set
OUT="${OUT:-output/${BACKEND}_full_coco}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXTRA=()
[ -n "$N_SAMPLES" ] && EXTRA+=(--max-samples "$N_SAMPLES")

common=(--model "$MODEL" --backend "$BACKEND" --data "$DATA_ROOT"
        --steps "$STEPS" --cfg "$CFG" --prompt "$PROMPT" --output "$OUT")

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" "${EXTRA[@]}" "$@"
  echo "[launch] DONE -> $OUT/"
  exit 0
fi

# Multi-GPU: one shard per GPU, then a dependent merge.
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
