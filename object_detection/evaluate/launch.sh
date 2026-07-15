#!/usr/bin/env bash
# Launch COCO val2017 per-class detection + instance-seg evaluation.
#
# Required env:
#   DATA_ROOT   path to COCO 2017 root (must contain val2017/ + annotations/)
#
# Optional env:
#   PYTHON=python  N_GPUS=1  BACKEND=qwen  MODEL=Qwen/Qwen-Image-Edit-2511
#   STEPS=40  OUT=output/${BACKEND}_detection_perclass_coco
#
# usage:
#   DATA_ROOT=/path/to/coco_2017 bash evaluate/launch.sh
#   DATA_ROOT=... N_GPUS=8 MODEL=FireRedTeam/FireRed-Image-Edit-1.0 BACKEND=firered bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$(dirname "$0")")"

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/coco_2017}"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
BACKEND="${BACKEND:-qwen}"
STEPS="${STEPS:-40}"
N_GPUS="${N_GPUS:-1}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run_perclass_coco.py --model "$MODEL" --backend "$BACKEND" \
    --data "$DATA_ROOT" --steps "$STEPS" "$@"
  exit 0
fi

mkdir -p output
TAG="$(basename "${MODEL%/}")_$(hostname -s)"
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run_perclass_coco.py \
    --model "$MODEL" --backend "$BACKEND" --data "$DATA_ROOT" --steps "$STEPS" \
    --shard-id "$i" --n-shards "$N_GPUS" "$@" \
    > "output/${TAG}_shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
