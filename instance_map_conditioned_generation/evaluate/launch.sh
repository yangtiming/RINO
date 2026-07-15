#!/usr/bin/env bash
# Launch instance-map conditioned generation on COCO2017 val.
# Invoke from the task root:  cd instance_map_conditioned_generation && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
BACKEND="${BACKEND:-qwen}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
STEPS="${STEPS:-40}"
CFG="${CFG:-4.0}"
SEED="${SEED:-0}"
N_GPUS="${N_GPUS:-1}"
STYLE="${STYLE:-mask}"                   # mask / box (space-separated for both)
RESOLUTION="${RESOLUTION:-original}"     # 512 / 1024 / original / native
ANN="${ANN:-/path/to/data/coco2017/annotations/instances_val2017.json}"
CAP="${CAP:-/path/to/data/coco2017/annotations/captions_val2017.json}"
IMG_DIR="${IMG_DIR:-/path/to/data/coco2017/images/val2017}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

common=(--ann "$ANN" --captions "$CAP" --image-dir "$IMG_DIR"
        --model "$MODEL" --backend "$BACKEND"
        --steps "$STEPS" --cfg "$CFG" --seed "$SEED"
        --style $STYLE --resolution "$RESOLUTION" --save-gen)

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" "$@"
  echo "[launch] DONE"
  exit 0
fi

# Multi-GPU: run.py has built-in --n-shards/--shard-id (stride sharding).
mkdir -p output/logs
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run.py "${common[@]}" \
    --n-shards "$N_GPUS" --shard-id "$i" "$@" \
    > "output/logs/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[launch] DONE"
