#!/usr/bin/env bash
# Runs after the shard array (afterok dependency). CPU-only: aggregates the
# per-shard condition-fidelity metrics, concatenates the AUR manifests, and
# assembles a merged symlink view of all shards.
#SBATCH --job-name=rino_finalize
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/projects/rino/logs/rino_finalize_%j.out
set -euo pipefail

PROJECT_DIR="/path/to/projects/rino"
ENV_NAME="${ENV_NAME:-rino_edge}"

TASK="${TASK:-canny}"
NUM_SHARDS="${NUM_SHARDS:-32}"
NUM_GROUPS="${NUM_GROUPS:-4}"
NUM_STEPS="${NUM_STEPS:-30}"
RUN_PREFIX="${RUN_PREFIX:-canny_full_g${NUM_GROUPS}_s${NUM_STEPS}}"
DATASET_KEY="${DATASET_KEY:-MultiGen-20M_canny_eval}"
DATASET_SPLIT="${DATASET_SPLIT:-validation}"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/scripts/rino_env.sh"

RUNS_ROOT="${RINO_OUTPUT_DIR}/${DATASET_KEY}/${DATASET_SPLIT}"
echo "host=$(hostname) finalize run_prefix=${RUN_PREFIX} runs_root=${RUNS_ROOT}"

python scripts/rino_finalize.py \
  --runs-root "${RUNS_ROOT}" \
  --run-prefix "${RUN_PREFIX}" \
  --num-shards "${NUM_SHARDS}" \
  --num-groups "${NUM_GROUPS}" \
  --build-merged

# The authoritative RINO score is cv2.Canny(100,200) (the ControlNet++
# extractor), NOT the kornia per-chunk numbers. The step above only builds the
# merged RGB view; chain a GPU job to re-score it with cv2 and write
# edge_results_cv2_aggregated.json (the final number).
MERGED_DIR="${RUNS_ROOT}/${RUN_PREFIX}_merged"
echo "Chaining cv2.Canny(100,200) re-score on ${MERGED_DIR}"
sbatch --export=ALL,MERGED_DIR="${MERGED_DIR}",NUM_GROUPS="${NUM_GROUPS}" \
  "${PROJECT_DIR}/scripts/rino_finalize_cv2.sbatch"

echo "Finalize done (cv2 re-score submitted)."
