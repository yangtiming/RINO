#!/usr/bin/env bash
#SBATCH --job-name=scfid_pre
#SBATCH --partition=cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/path/to/projects/rino/logs/scfid_pre_%j.out
set -euo pipefail
cd /path/to/projects/rino
source /path/to/miniconda3/etc/profile.d/conda.sh; conda activate rino_edge
source scripts/rino_env.sh
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE 2>/dev/null || true
python scripts/sharded_cleanfid.py --mode predownload --total 5000 --num-groups 4
