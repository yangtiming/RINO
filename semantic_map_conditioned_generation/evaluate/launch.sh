#!/usr/bin/env bash
# Launch semantic-segmentation-map conditioned generation evaluation.
# Invoke from the task root:  cd semantic_map_conditioned_generation && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
DATA="${DATA:?set DATA=/path/to/Captioned_ADE20K or Captioned_COCOStuff}"
BACKEND="${BACKEND:-qwen}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
STEPS="${STEPS:-40}"
CFG="${CFG:-4.0}"
SEED="${SEED:-0}"
INDEX="${INDEX:-0-99}"                   # sample indices; supports singles + ranges
N_GPUS="${N_GPUS:-1}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

common=(--data "$DATA" --model "$MODEL" --backend "$BACKEND"
        --steps "$STEPS" --cfg "$CFG" --seed "$SEED")

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" --index $INDEX "$@"
  echo "[launch] DONE"
  exit 0
fi

# Multi-GPU: shard the index range round-robin (stride N_GPUS).
mkdir -p output/logs
pids=()
for i in $(seq 0 $((N_GPUS - 1))); do
  # Build stride-sharded index list for GPU i.
  SHARD_IDX=$($PYTHON - <<EOF
def parse(tok):
    out = []
    for t in tok.split():
        if '-' in t:
            lo, hi = t.split('-', 1)
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(t))
    return out
idx = parse("$INDEX")
print(" ".join(str(x) for x in idx[$i::$N_GPUS]))
EOF
)
  CUDA_VISIBLE_DEVICES="$i" "$PYTHON" evaluate/run.py "${common[@]}" \
    --index $SHARD_IDX "$@" \
    > "output/logs/shard_${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[launch] DONE"
