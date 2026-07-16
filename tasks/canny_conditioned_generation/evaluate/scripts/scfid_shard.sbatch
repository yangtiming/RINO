#!/usr/bin/env bash
#SBATCH --job-name=scfid_shard
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --requeue
#SBATCH --output=/path/to/projects/rino/logs/scfid_shard_%j.out
set -euo pipefail
cd /path/to/projects/rino
source /path/to/miniconda3/etc/profile.d/conda.sh; conda activate rino_edge
export RINO_OFFLINE=1; source scripts/rino_env.sh
: "${MERGED_DIR:?}" "${SHARD_START:?}" "${SHARD_COUNT:?}" "${SHARD_OUT:?}"
python scripts/sharded_cleanfid.py --mode shard --merged-dir "$MERGED_DIR" \
  --start "$SHARD_START" --count "$SHARD_COUNT" --out "$SHARD_OUT" --total 5000 --num-groups 4
