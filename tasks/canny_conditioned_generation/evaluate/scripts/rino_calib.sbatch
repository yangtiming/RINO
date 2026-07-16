#!/usr/bin/env bash
#SBATCH --job-name=rino_calib
#SBATCH --partition=general
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/projects/rino/logs/rino_calib_%j.out
set -euo pipefail

PROJECT_DIR="/path/to/projects/rino"
ENV_NAME="${ENV_NAME:-rino_edge}"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/scripts/rino_env.sh"

echo "host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "HF_HUB_CACHE=${HF_HUB_CACHE}"

t0=$(date +%s)
echo "=== model download + load + 8 generations (groups=1, steps=30) ==="
# This both warms the shared model cache and measures pure generation time
# (rino_edge_eval prints 'Generation complete: N samples in Xs', measured
#  AFTER model load, so it isolates per-image throughput at the real step count).
python rino_edge_eval.py \
  --task canny \
  --mode generate \
  --run-name calib_l40s \
  --start-index 0 \
  --max-samples 8 \
  --num-groups 1 \
  --num-inference-steps 30 \
  --true-cfg-scale 4.0 \
  --cpu-offload \
  --disable-progress \
  --no-skip-existing \
  --cache-dir "${HF_DATASETS_CACHE}" \
  --output-dir "${RINO_OUTPUT_DIR}" \
  --model-cache-dir "${RINO_MODEL_CACHE_DIR}"
t1=$(date +%s)
echo "=== TOTAL wall (download+load+8 gens) = $((t1 - t0))s ==="
echo "=== model cache size ==="
du -sh "${HF_HUB_CACHE}" || true
