#!/usr/bin/env bash
# FINAL score for a RINO run: re-extract canny with cv2.Canny(100,200) (the
# ControlNet++ extractor) from the merged generated RGB and compute F1/SSIM/PSNR.
# This is the authoritative metric (NOT the kornia per-chunk numbers). Needs a
# GPU for MS-SSIM. Chained automatically by rino_finalize.sbatch once the merged
# symlink view is built. Inputs via env: MERGED_DIR, NUM_GROUPS.
#SBATCH --job-name=rino_finalize_cv2
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/projects/rino/logs/rino_finalize_cv2_%j.out
set -euo pipefail

PROJECT_DIR="/path/to/projects/rino"
ENV_NAME="${ENV_NAME:-rino_edge}"
NUM_GROUPS="${NUM_GROUPS:-4}"
: "${MERGED_DIR:?MERGED_DIR required}"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/scripts/rino_env.sh"

echo "host=$(hostname) cv2.Canny(100,200) re-score merged=${MERGED_DIR} groups=${NUM_GROUPS}"
python scripts/rino_rescore_cv2.py \
  --merged-dir "${MERGED_DIR}" \
  --num-groups "${NUM_GROUPS}" \
  --out "${MERGED_DIR}/edge_results_cv2_aggregated.json"

echo "=== cv2.Canny(100,200) FINAL score ==="
cat "${MERGED_DIR}/edge_results_cv2_aggregated.json"
