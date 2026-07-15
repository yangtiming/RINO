#!/usr/bin/env bash
# Fan out sharded clean-FID + CLIP for the 3 runs (canny / caption-only / vlm-text):
# 8 shards/run = 24 shards across 8 general + 16 preempt, each run + a CPU aggregate.
# Assumes scfid_pre.sbatch already cached the Inception + CLIP (no dependency).
set -euo pipefail
PROJECT=/path/to/projects/rino
ROOT=/path/to/user_data/rino/work_dirs/rino_eval_dirs/MultiGen-20M_canny_eval/validation
RUNS=(canny_full_g4_s30_merged caponly_g4_s30_merged vlmtext_g4_s30_merged)
K=8; PER=625
gidx=0
for run in "${RUNS[@]}"; do
  M="$ROOT/$run"
  SHARD_DIR="$M/cleanfid_shards"
  deps=""
  for i in $(seq 0 $((K-1))); do
    start=$(( i * PER ))
    out="$SHARD_DIR/shard_$(printf '%02d' "$i").pt"
    if [ "$gidx" -lt 8 ]; then P=general; Q=normal; else P=preempt; Q=preempt_qos; fi
    J=$(sbatch --parsable --partition="$P" --qos="$Q" \
        --export=ALL,MERGED_DIR="$M",SHARD_START="$start",SHARD_COUNT="$PER",SHARD_OUT="$out" \
        "$PROJECT/scripts/scfid_shard.sbatch")
    deps="${deps}:${J}"
    gidx=$((gidx+1))
  done
  AGG=$(sbatch --parsable --dependency=afterok"${deps}" \
        --export=ALL,SHARD_DIR="$SHARD_DIR",AGG_OUT="$M/fid_clip_cleanfid.json" \
        "$PROJECT/scripts/scfid_agg.sbatch")
  echo "$run -> aggregate $AGG (out: $M/fid_clip_cleanfid.json)"
done
