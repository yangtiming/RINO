#!/usr/bin/env bash
# Sequentially run Qwen / LongCat / FireRed on RefCOCOg UMD val with the same
# diff decoder. Each backend gets all 8 GPUs in turn.
#
# Required env:
#   DATA_ROOT    refcocog UMD root
#   IMAGES_DIR   COCO 2014 train2014 image dir
#
# Optional env:
#   PYTHON=python  N_GPUS=8  DECODER=diff  DIFF_THR=40  STEPS=40  SPLIT=val
#   OUT_PARENT=output/full_d1_paint_red
#
# usage:
#   DATA_ROOT=... IMAGES_DIR=... bash evaluate/run_full_3models.sh
set -uo pipefail
cd "$(dirname "$(dirname "$0")")"

OUT_PARENT="${OUT_PARENT:-output/full_d1_paint_red}"
N_GPUS="${N_GPUS:-8}"
DECODER="${DECODER:-diff}"
DIFF_THR="${DIFF_THR:-40}"
STEPS="${STEPS:-40}"
SPLIT="${SPLIT:-val}"

log() { printf "[chain %(%F %T)T] %s\n" -1 "$*"; }

run_one() {
    local BACKEND=$1
    local MODEL=$2
    log "starting ${BACKEND}"
    N_GPUS=${N_GPUS} DECODER=${DECODER} DIFF_THR=${DIFF_THR} \
      STEPS=${STEPS} SPLIT=${SPLIT} \
      MODEL=${MODEL} BACKEND=${BACKEND} \
      bash evaluate/launch.sh --output "${OUT_PARENT}"
    log "${BACKEND} done"
}

run_one qwen    Qwen/Qwen-Image-Edit-2511
run_one longcat meituan-longcat/LongCat-Image-Edit
run_one firered FireRedTeam/FireRed-Image-Edit-1.0

log "all 3 backends finished — running merge"
PY="${PYTHON:-python}"
for tag in \
    "Qwen-Image-Edit-2511_referring_expression_refcocog_umd_${SPLIT}" \
    "LongCat-Image-Edit_referring_expression_refcocog_umd_${SPLIT}" \
    "FireRed-Image-Edit-1.0_referring_expression_refcocog_umd_${SPLIT}" ; do
  d="$OUT_PARENT/$tag"
  if [ -d "$d" ]; then
    log "merging $tag"
    "$PY" evaluate/merge.py "$d" || log "merge failed for $tag"
  fi
done
log "chain complete"
