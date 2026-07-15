#!/usr/bin/env bash
# Sequentially run Qwen / FireRed / LongCat on full SACo attributes split.
# Configured for the winning prompt setup: cfg=12, steps=20, simpleNG prompt,
# binary_inv decoder.
set -uo pipefail

COMMON="CFG=12 STEPS=20 N_GPUS=8 N_SAMPLES=9245 DECODER=binary_inv SAMPLING=uniform"

run_one() {
    local NAME=$1
    local BACKEND=$2
    local MODEL=$3
    local OUT=output/${NAME}_full_attrA
    echo "============================================================"
    echo "[$(date '+%F %T')] starting ${NAME} -> ${OUT}"
    echo "============================================================"
    env BACKEND=${BACKEND} MODEL=${MODEL} ${COMMON} OUT=${OUT} \
        bash evaluate/launch.sh \
        > output/${NAME}_full_attrA_launch.log 2>&1
    local RC=$?
    echo "[$(date '+%F %T')] ${NAME} finished, exit=${RC}"
    return ${RC}
}

run_one qwen    qwen     Qwen/Qwen-Image-Edit-2511
run_one firered firered  FireRedTeam/FireRed-Image-Edit-1.0
run_one longcat longcat  meituan-longcat/LongCat-Image-Edit

echo "============================================================"
echo "[$(date '+%F %T')] all 3 models complete"
echo "============================================================"
