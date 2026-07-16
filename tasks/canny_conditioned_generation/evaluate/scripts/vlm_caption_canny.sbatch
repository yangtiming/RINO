#!/usr/bin/env bash
# VLM pre-pass for the vlm_text baseline: describe every canny annotation with a
# vision-language model (Qwen2.5-VL via vLLM) -> {uid, desc} jsonl cache.
# Runs ONLINE (Qwen2.5-VL is not in the cache yet) on the stable general
# partition so the one-time ~16GB download isn't interrupted by preemption.
# Resume-safe: re-submitting continues from the existing jsonl.
#SBATCH --job-name=vlm_caption
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/projects/rino/logs/vlm_caption_%j.out
set -euo pipefail

# verl env: vLLM 0.8.5.post1 on torch cu124 — the same CUDA family the rino_edge
# fleet already runs cluster-wide. The cu128 envs (opd2/verl_bw) only init on the
# newer-driver nodes (e.g. driver 575), so they fail unpredictably on older-driver
# nodes; cu124 is safe everywhere.
PROJECT_DIR="/path/to/projects/rino"
ENV_NAME="${ENV_NAME:-verl}"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"
cd "${PROJECT_DIR}"
# Shared HF caches (HF_HUB_CACHE -> the 500G NFS area). Do NOT set RINO_OFFLINE:
# this job must reach the Hub to download Qwen2.5-VL the first time.
source "${PROJECT_DIR}/scripts/rino_env.sh"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE 2>/dev/null || true

VALID_ROOT="${RINO_OUTPUT_DIR}/MultiGen-20M_canny_eval/validation"
ANNO_DIR="${ANNO_DIR:-${VALID_ROOT}/canny_full_g4_s30_merged/annotations}"
OUT="${OUT:-${VALID_ROOT}/vlm_edge_desc/qwen25vl7b.jsonl}"
MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
MAX_IMAGES="${MAX_IMAGES:-}"

echo "host=$(hostname) job=${SLURM_JOB_ID} model=${MODEL}"
echo "anno=${ANNO_DIR}"
echo "out=${OUT}"

python scripts/vlm_caption_canny.py \
  --annotations-dir "${ANNO_DIR}" \
  --out "${OUT}" \
  --model "${MODEL}" \
  ${MAX_IMAGES:+--max-images "${MAX_IMAGES}"}

echo "VLM caption pre-pass done -> ${OUT}"
