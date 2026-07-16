#!/usr/bin/env bash
# Sharded image-edit run on SA-Co positives across multiple GPUs.
#
# Required env:
#   DATA_ROOT   path to SACo-Gold dataset root (must contain
#               gold_<split>_merged_{a,b,c}_release_test.json and images/)
#
# Optional env (with defaults):
#   PYTHON=python  N_GPUS=8  N_SAMPLES=9245  DECODER=binary_inv
#   SACO_SPLIT=attributes  BACKEND=qwen  MODEL=Qwen/Qwen-Image-Edit-2511
#   STEPS=20  CFG=12  SAMPLING=uniform  OUT=output/qwen_full_attrA
#
# usage:
#   DATA_ROOT=/path/to/SACo-Gold bash evaluate/launch.sh
set -euo pipefail

DATA_ROOT="${DATA_ROOT:?set DATA_ROOT=/path/to/SACo-Gold}"
SACO_SPLIT="${SACO_SPLIT:-attributes}"
JSON_A="${JSON_A:-${DATA_ROOT}/gold_${SACO_SPLIT}_merged_a_release_test.json}"
JSON_B="${JSON_B:-${DATA_ROOT}/gold_${SACO_SPLIT}_merged_b_release_test.json}"
JSON_C="${JSON_C:-${DATA_ROOT}/gold_${SACO_SPLIT}_merged_c_release_test.json}"
IMAGES="${IMAGES:-${DATA_ROOT}/images/metaclip/metaclip-images}"

PYTHON="${PYTHON:-python}"
N_GPUS="${N_GPUS:-8}"
N_SAMPLES="${N_SAMPLES:-9245}"
DECODER="${DECODER:-binary_inv}"
BACKEND="${BACKEND:-qwen}"
MODEL="${MODEL:-Qwen/Qwen-Image-Edit-2511}"
STEPS="${STEPS:-20}"
CFG="${CFG:-12}"
SAMPLING="${SAMPLING:-uniform}"   # "uniform" or "head" (first-N positives)
OUT="${OUT:-output/${BACKEND}_full_${SACO_SPLIT}A}"

PER_SHARD=$(( (N_SAMPLES + N_GPUS - 1) / N_GPUS ))
echo "n_gpus=${N_GPUS}  n_samples=${N_SAMPLES}  per_shard=${PER_SHARD}  decoder=${DECODER}"
echo "out=${OUT}"
mkdir -p "${OUT}/shards" "${OUT}/logs"

START=$(date +%s)
PIDS=()
for SHARD in $(seq 0 $((N_GPUS - 1))); do
    OFFSET=$((SHARD * PER_SHARD))
    REMAIN=$((N_SAMPLES - OFFSET))
    if [[ ${REMAIN} -le 0 ]]; then break; fi
    MAX=${PER_SHARD}
    if [[ ${REMAIN} -lt ${MAX} ]]; then MAX=${REMAIN}; fi
    SHARD_OUT="${OUT}/shards/shard_${SHARD}"
    LOG="${OUT}/logs/shard_${SHARD}.log"
    echo "[launch] gpu ${SHARD} offset=${OFFSET} max=${MAX} -> ${SHARD_OUT}"
    if [[ "${SAMPLING}" == "uniform" ]]; then
        EXTRA="--uniform-sample ${N_SAMPLES} --offset ${OFFSET} --max-samples ${MAX}"
    else
        EXTRA="--offset ${OFFSET} --max-samples ${MAX} --positives-only"
    fi
    CUDA_VISIBLE_DEVICES=${SHARD} \
        "${PYTHON}" evaluate/run.py \
            --json "${JSON_A}" --images "${IMAGES}" \
            --output "${SHARD_OUT}" --model "${MODEL}" --backend "${BACKEND}" \
            --steps "${STEPS}" --cfg "${CFG}" --decoder "${DECODER}" \
            ${EXTRA} \
            > "${LOG}" 2>&1 &
    PIDS+=($!)
done

echo "[launch] waiting on PIDs: ${PIDS[*]}"
FAIL=0
for PID in "${PIDS[@]}"; do
    if ! wait "${PID}"; then echo "[launch] PID=${PID} FAILED"; FAIL=1; fi
done
END=$(date +%s)
echo "[launch] elapsed = $((END - START))s"
if [[ ${FAIL} -ne 0 ]]; then
    echo "[launch] at least one shard failed -- see ${OUT}/logs/"
    exit 1
fi

# Merge per-shard pred caches into a single pred dir + re-eval over the union.
mkdir -p "${OUT}/pred"
for SD in "${OUT}/shards/shard_"*; do
    if [[ -d "${SD}/pred" ]]; then cp -a "${SD}/pred/." "${OUT}/pred/"; fi
done
echo "[launch] merged $(ls "${OUT}/pred" | wc -l) cached preds"

if [[ "${SAMPLING}" == "uniform" ]]; then
    MERGE_EXTRA="--uniform-sample ${N_SAMPLES}"
else
    MERGE_EXTRA="--max-samples ${N_SAMPLES} --positives-only"
fi
"${PYTHON}" evaluate/run.py \
    --json "${JSON_A}" --json-b "${JSON_B}" --json-c "${JSON_C}" \
    --images "${IMAGES}" --output "${OUT}" --decoder "${DECODER}" \
    ${MERGE_EXTRA} --eval-only --official-eval \
    2>&1 | tee "${OUT}/merged_eval.log"

echo "[launch] DONE -> ${OUT}/"
