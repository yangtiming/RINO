#!/usr/bin/env bash
set -u

ROOT="${ROOT:-$(pwd)}"
PYTHON="${PYTHON:-$ROOT/envs/rino-clean/bin/python}"
MANIFEST="${MANIFEST:-experiments/bbox_coco2017/official/manifest_coco2017_val_512_text_full.jsonl}"
OUT_BASE="${OUT_BASE:-experiments/bbox_coco2017/official/outputs/qwen_2511_full_s40_sharded}"
LOG_DIR="${LOG_DIR:-experiments/bbox_coco2017/official/logs}"
STEPS="${STEPS:-40}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen-Image-Edit-2511}"
PIPELINE="${PIPELINE:-auto}"
RUN_ID="${RUN_ID:-bbox_qwen_main}"
SEED="${SEED:-0}"
OFFLOAD_MODE="${OFFLOAD_MODE:-model}"
CPU_OFFLOAD="${CPU_OFFLOAD:-true}"
TRUE_CFG_SCALE="${TRUE_CFG_SCALE:-4.0}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-1.0}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT- }"
VAE_TILING="${VAE_TILING:-false}"
NUM_SHARDS="${NUM_SHARDS:-4}"
SHARD_OFFSET="${SHARD_OFFSET:-0}"
SHARD_INDICES="${SHARD_INDICES:-}"
GPUS="${GPUS:-0 1 2 3}"
LIMIT="${LIMIT:-}"
START="${START:-0}"
MAX_NEW_SAMPLES="${MAX_NEW_SAMPLES:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"

cd "$ROOT"
mkdir -p "$OUT_BASE" "$LOG_DIR"

GPU_LOG="$LOG_DIR/qwen_4gpu_sharded_${STAMP}_gpu.csv"

monitor() {
  while true; do
    nvidia-smi \
      --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
      --format=csv,noheader,nounits >> "$GPU_LOG"
    sleep 2
  done
}

monitor &
MON_PID=$!

cleanup() {
  kill "$MON_PID" 2>/dev/null || true
  wait "$MON_PID" 2>/dev/null || true
}
trap cleanup EXIT

pids=()
status=0
gpu_list=($GPUS)
shard_list=()
if [[ -n "$SHARD_INDICES" ]]; then
  shard_list=($SHARD_INDICES)
  if [[ "${#gpu_list[@]}" -ne "${#shard_list[@]}" ]]; then
    echo "GPUS and SHARD_INDICES must have the same number of entries" >&2
    exit 2
  fi
fi

for position in "${!gpu_list[@]}"; do
  gpu="${gpu_list[$position]}"
  if [[ -n "$SHARD_INDICES" ]]; then
    shard_index="${shard_list[$position]}"
  else
    shard_index=$((gpu + SHARD_OFFSET))
  fi
  out_dir="$OUT_BASE/gpu${shard_index}"
  mkdir -p "$out_dir"
  limit_args=()
  if [[ -n "$LIMIT" ]]; then
    limit_args=(--limit "$LIMIT")
  fi
  chunk_args=()
  if [[ -n "$MAX_NEW_SAMPLES" ]]; then
    chunk_args=(--max-new-samples "$MAX_NEW_SAMPLES")
  fi
  offload_args=(--cpu-offload)
  if [[ "$CPU_OFFLOAD" == "false" || "$CPU_OFFLOAD" == "0" ]]; then
    offload_args=(--no-cpu-offload)
  fi
  vae_args=(--no-vae-tiling)
  if [[ "$VAE_TILING" == "true" || "$VAE_TILING" == "1" ]]; then
    vae_args=(--vae-tiling)
  fi
  (
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" evaluate/run.py \
      --manifest "$MANIFEST" \
      --model-id "$MODEL_ID" \
      --pipeline "$PIPELINE" \
      --run-id "$RUN_ID" \
      --start "$START" \
      "${limit_args[@]}" \
      --num-shards "$NUM_SHARDS" \
      --shard-index "$shard_index" \
      "${chunk_args[@]}" \
      --seed "$SEED" \
      "${offload_args[@]}" \
      "${vae_args[@]}" \
      --offload-mode "$OFFLOAD_MODE" \
      --num-inference-steps "$STEPS" \
      --true-cfg-scale "$TRUE_CFG_SCALE" \
      --guidance-scale "$GUIDANCE_SCALE" \
      --negative-prompt "$NEGATIVE_PROMPT" \
      --output-dir "$out_dir" \
      --results-jsonl "$out_dir/results.jsonl"
  ) > "$out_dir/run_${STAMP}.log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

echo "[done] status=$status gpu_log=$GPU_LOG"
exit "$status"
