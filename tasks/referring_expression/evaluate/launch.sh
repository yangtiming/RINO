#!/usr/bin/env bash
# Launch referring-expression evaluation on RefCOCOg UMD val.
#
# Required env:
#   DATA_ROOT    refcocog UMD root (must contain data/<split>.parquet)
#   IMAGES_DIR   flat dir of COCO_train2014_*.jpg
#
# Optional env:
#   PYTHON=python  N_GPUS=8  BACKEND=qwen  MODEL=Qwen/Qwen-Image-Edit-2511
#   SPLIT=val  EXPRESSIONS=all  DECODER=diff  DIFF_THR=40  STEPS=40
#   OUT=output/${BACKEND}_referring_expression_refcocog_umd_${SPLIT}
#
# usage:
#   DATA_ROOT=/path/to/refcocog_umd IMAGES_DIR=/path/to/coco_2014/train2014 \
#     bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$(dirname "$0")")"

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/refcocog_umd}"
IMAGES_DIR="${IMAGES_DIR:?set IMAGES_DIR=/path/to/coco_2014/train2014}"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
BACKEND="${BACKEND:-qwen}"
SPLIT="${SPLIT:-val}"
EXPRESSIONS="${EXPRESSIONS:-all}"
DECODER="${DECODER:-diff}"
DIFF_THR="${DIFF_THR:-40}"
STEPS="${STEPS:-40}"
N_GPUS="${N_GPUS:-1}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py --model "$MODEL" --backend "$BACKEND" \
    --data "$DATA_ROOT" --images-dir "$IMAGES_DIR" \
    --split "$SPLIT" --expressions "$EXPRESSIONS" \
    --decoder "$DECODER" --diff-thr "$DIFF_THR" \
    --steps "$STEPS" "$@"
  exit 0
fi

mkdir -p output
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run.py \
    --model "$MODEL" --backend "$BACKEND" \
    --data "$DATA_ROOT" --images-dir "$IMAGES_DIR" \
    --split "$SPLIT" --expressions "$EXPRESSIONS" \
    --decoder "$DECODER" --diff-thr "$DIFF_THR" \
    --steps "$STEPS" \
    --shard-id "$i" --n-shards "$N_GPUS" "$@" \
    > "output/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
