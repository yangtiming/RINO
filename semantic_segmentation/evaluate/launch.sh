#!/usr/bin/env bash
# Launch semantic-segmentation evaluation. Edit MODEL / DATA / PY for your machine.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
MODEL="${MODEL:-/path/to/models/Qwen-Image-Edit-2511}"
BACKEND="${BACKEND:-qwen}"
DATA="${DATA:-/path/to/data/Cityscapes}"
STEPS="${STEPS:-40}"
N_GPUS="${N_GPUS:-1}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$N_GPUS" -le 1 ]; then
  "$PY" evaluate/run.py --model "$MODEL" --backend "$BACKEND" \
    --data "$DATA" --steps "$STEPS" "$@"
  exit 0
fi

pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="$i" "$PY" evaluate/run.py \
    --model "$MODEL" --backend "$BACKEND" --data "$DATA" --steps "$STEPS" \
    --shard-id "$i" --n-shards "$N_GPUS" "$@" \
    > "output/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

"$PY" evaluate/run.py --model "$MODEL" --backend "$BACKEND" --data "$DATA" \
  --steps "$STEPS" --n-shards "$N_GPUS" --merge "$@"
