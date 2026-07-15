#!/usr/bin/env bash
# Shard one panoptic model across N GPUs, then merge per-shard results.
# Invoke from the task root:  cd panoptic_segmentation && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/<dataset> (Cityscapes / ADE20K / COCO panoptic root)}"
PYTHON="${PYTHON:-python}"
BACKEND="${BACKEND:-qwen}"                 # qwen / firered / longcat
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
DATASET="${DATASET:-}"                      # empty = auto-detect from DATA_ROOT
N_GPUS="${N_GPUS:-8}"
STEPS="${STEPS:-40}"
N_SAMPLES="${N_SAMPLES:-}"                  # empty = full set
OUT="${OUT:-}"                              # empty = output/<backend>_full_<dataset>

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXTRA=()
[ -n "$N_SAMPLES" ] && EXTRA+=(--max-samples "$N_SAMPLES")
[ -n "$DATASET" ]   && EXTRA+=(--dataset "$DATASET")
[ -n "$OUT" ]       && EXTRA+=(--output "$OUT")

common=(--model "$MODEL" --backend "$BACKEND" --data "$DATA_ROOT" --steps "$STEPS")

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" "${EXTRA[@]}" "$@"
  echo "[launch] DONE"
  exit 0
fi

# Multi-GPU: one shard per GPU, then a dependent merge.
LOGDIR="${OUT:-output}/logs"
mkdir -p "$LOGDIR"
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run.py "${common[@]}" \
    --shard-id "$i" --n-shards "$N_GPUS" "${EXTRA[@]}" "$@" \
    > "$LOGDIR/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

"$PYTHON" evaluate/run.py "${common[@]}" --n-shards "$N_GPUS" --merge "${EXTRA[@]}"
echo "[launch] DONE"
