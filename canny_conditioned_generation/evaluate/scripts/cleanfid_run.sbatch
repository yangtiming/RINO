#!/usr/bin/env bash
#SBATCH --job-name=cfid_run
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/path/to/projects/rino/logs/cfid_run_%j.out
set -euo pipefail
cd /path/to/projects/rino
source /path/to/miniconda3/etc/profile.d/conda.sh; conda activate rino_edge
source scripts/rino_env.sh
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE 2>/dev/null || true
: "${MERGED_DIR:?}" "${OUT:?}"
echo "host=$(hostname) run=${MERGED_DIR}"
python scripts/cleanfid_clip2.py --mode run --merged-dir "${MERGED_DIR}" \
  --clip-model "${CLIP_MODEL:-openai/clip-vit-base-patch16}" --out "${OUT}"
echo "=== result ==="; cat "${OUT}"
