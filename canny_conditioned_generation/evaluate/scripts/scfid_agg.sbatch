#!/usr/bin/env bash
#SBATCH --job-name=scfid_agg
#SBATCH --partition=cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/path/to/projects/rino/logs/scfid_agg_%j.out
set -euo pipefail
cd /path/to/projects/rino
source /path/to/miniconda3/etc/profile.d/conda.sh; conda activate rino_edge
export RINO_OFFLINE=1; source scripts/rino_env.sh
: "${SHARD_DIR:?}" "${AGG_OUT:?}"
python scripts/sharded_cleanfid.py --mode aggregate --shard-dir "$SHARD_DIR" --out "$AGG_OUT" --num-groups 4
echo "=== result ==="; cat "$AGG_OUT"
