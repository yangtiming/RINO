#!/usr/bin/env bash
# Shard one editor across N GPUs on Human-Art val + merge per-shard results.
# Invoke from the task root:  cd human_pose_generation && bash evaluate/launch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/HumanArt (with images/ + pose/)}"
PYTHON="${PYTHON:-python}"
BACKEND="${BACKEND:-qwen}"                    # qwen / longcat / firered
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
N_GPUS="${N_GPUS:-8}"
STEPS="${STEPS:-40}"                          # Qwen/FireRed default; LongCat uses 50
CFG="${CFG:-4.0}"                             # Qwen/FireRed default; LongCat uses 4.5
PROMPT="${PROMPT:-evaluate/prompt.txt}"
N_SAMPLES="${N_SAMPLES:-}"                     # empty = full 4,750
SCENARIOS="${SCENARIOS:-}"                     # empty = all 19 scenarios
OUT="${OUT:-output/${BACKEND}_full_humanart}"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXTRA=()
[ -n "$N_SAMPLES" ] && EXTRA+=(--max-samples "$N_SAMPLES")
[ -n "$SCENARIOS" ] && EXTRA+=(--scenarios "$SCENARIOS")

common=(--model "$MODEL" --backend "$BACKEND" --data "$DATA_ROOT"
        --steps "$STEPS" --cfg "$CFG" --prompt "$PROMPT" --output "$OUT")

if [ "$N_GPUS" -le 1 ]; then
  "$PYTHON" evaluate/run.py "${common[@]}" "${EXTRA[@]}" "$@"
  echo "[launch] DONE -> $OUT/"
  exit 0
fi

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
