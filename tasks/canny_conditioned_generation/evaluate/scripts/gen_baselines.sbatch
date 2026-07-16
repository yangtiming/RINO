#!/usr/bin/env bash
#SBATCH --job-name=gen_base
#SBATCH --partition=general
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/path/to/projects/rino/logs/gen_base_%j.out
set -euo pipefail
cd /path/to/projects/rino
source /path/to/miniconda3/etc/profile.d/conda.sh; conda activate rino_edge
# NOTE: no RINO_OFFLINE -- first run downloads SD1.5 + 2 controlnets (~6GB).
source scripts/rino_env.sh
MERGED="${RINO_OUTPUT_DIR}/MultiGen-20M_canny_eval/validation/canny_full_g4_s30_merged"
OUT="${RINO_OUTPUT_DIR}/MultiGen-20M_canny_eval/validation/baselines_ctrlnet"
: "${UIDS:?set UIDS}"
echo "host=$(hostname) merged=${MERGED} out=${OUT}"
echo "uids=${UIDS}"
srun python scripts/gen_ctrlnet_baselines.py \
  --merged "${MERGED}" --out "${OUT}" --uids "${UIDS}" \
  --steps 20 --guidance 7.5 --cond-scale 1.0 --resolution 512 --seed 42
echo "gen_baselines done."
