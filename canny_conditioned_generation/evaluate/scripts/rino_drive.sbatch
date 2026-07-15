#!/usr/bin/env bash
# Durable wrapper for the work-queue driver: runs rino_drive.py as a long-lived
# cpu-partition job so the run keeps submitting/tracking chunks autonomously,
# independent of any interactive/login session. The driver is restart-safe
# (reconstructs state from Slurm), so if this job ever dies it can just be
# resubmitted and will resume.
#SBATCH --job-name=rino_driver
#SBATCH --partition=cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=1-12:00:00
#SBATCH --output=/path/to/projects/rino/logs/rino_driver_%j.out
set -euo pipefail

PROJECT_DIR="/path/to/projects/rino"
cd "${PROJECT_DIR}"
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate rino_edge

# Run configuration (match the active run).
export TOTAL_SAMPLES="${TOTAL_SAMPLES:-5000}"
export CHUNK="${CHUNK:-15}"
export RUN_PREFIX="${RUN_PREFIX:-canny_full_g4_s30}"
export TASK="${TASK:-canny}"
export NUM_GROUPS="${NUM_GROUPS:-4}"
export NUM_STEPS="${NUM_STEPS:-30}"
export TRUE_CFG="${TRUE_CFG:-4.0}"
export BASELINE="${BASELINE:-none}"
export EDGE_DESC_FILE="${EDGE_DESC_FILE:-}"
export JOB_TAG="${JOB_TAG:-rc}"
export DATASET_KEY="${DATASET_KEY:-MultiGen-20M_canny_eval}"
export DATASET_SPLIT="${DATASET_SPLIT:-validation}"
export PREEMPT_TARGET="${PREEMPT_TARGET:-40}"
export GENERAL_TARGET="${GENERAL_TARGET:-16}"
export POLL_SECONDS="${POLL_SECONDS:-180}"

echo "driver job host=$(hostname) job=${SLURM_JOB_ID} starting rino_drive.py"
exec python -u scripts/rino_drive.py
