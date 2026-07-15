#!/usr/bin/env bash
# One small, quick chunk of the eval (a contiguous [SHARD_START, +SHARD_COUNT)
# index range). Designed to finish fast (~1-2h) so it completes before a
# preempt-partition preemption, and to lose nothing if it doesn't: every sample
# is checkpointed on disk and --skip-existing resumes on requeue.
#
# Submitted by scripts/rino_drive.py, which sets the range + chunk id and routes
# the job to preempt or general. Each chunk writes its OWN run dir
# (<RUN_PREFIX>_c<CHUNK_ID>) so concurrent chunks never share mutable files.
#SBATCH --job-name=rino_chunk
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/path/to/projects/rino/logs/rino_chunk_%j.out
set -euo pipefail

PROJECT_DIR="/path/to/projects/rino"
ENV_NAME="${ENV_NAME:-rino_edge}"

TASK="${TASK:-canny}"
NUM_GROUPS="${NUM_GROUPS:-4}"
NUM_STEPS="${NUM_STEPS:-30}"
TRUE_CFG="${TRUE_CFG:-4.0}"
BASELINE="${BASELINE:-none}"
EDGE_DESC_FILE="${EDGE_DESC_FILE:-}"
RUN_PREFIX="${RUN_PREFIX:-canny_full_g${NUM_GROUPS}_s${NUM_STEPS}}"

: "${SHARD_START:?SHARD_START required}"
: "${SHARD_COUNT:?SHARD_COUNT required}"
: "${CHUNK_ID:?CHUNK_ID required}"

RUN_NAME="${RUN_PREFIX}_c$(printf '%04d' "${CHUNK_ID}")"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"
cd "${PROJECT_DIR}"
export RINO_OFFLINE="${RINO_OFFLINE:-1}"
source "${PROJECT_DIR}/scripts/rino_env.sh"

echo "host=$(hostname) job=${SLURM_JOB_ID} chunk=${CHUNK_ID} range=[${SHARD_START},$((SHARD_START + SHARD_COUNT))) run=${RUN_NAME}"

srun python rino_edge_eval.py \
  --task "${TASK}" \
  --mode all \
  --run-name "${RUN_NAME}" \
  --start-index "${SHARD_START}" \
  --max-samples "${SHARD_COUNT}" \
  --num-groups "${NUM_GROUPS}" \
  --num-inference-steps "${NUM_STEPS}" \
  --true-cfg-scale "${TRUE_CFG}" \
  --baseline "${BASELINE}" \
  ${EDGE_DESC_FILE:+--edge-desc-file "${EDGE_DESC_FILE}"} \
  --cpu-offload \
  --disable-progress \
  --skip-existing \
  --cache-dir "${HF_DATASETS_CACHE}" \
  --output-dir "${RINO_OUTPUT_DIR}" \
  --model-cache-dir "${RINO_MODEL_CACHE_DIR}"

echo "chunk ${CHUNK_ID} done."
