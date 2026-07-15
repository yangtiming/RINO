#!/usr/bin/env bash
# Shared storage + cache configuration for RINO edge eval jobs.
#
# Sourced inside Slurm job bodies (srun wrapper + sbatch fleet). Keeps every
# large artifact off the 100G /home quota and on the 500G node-shared
# /data/user_data area. Crucially, HF_HUB_CACHE points at shared NFS (not the
# default node-local /scratch from ~/.bashrc) so a fleet of parallel jobs
# downloads the ~50GB Qwen-Image-Edit weights ONCE and all jobs reuse them.
#
# NOTE: only meaningful on a compute node; /data/user_data is not mounted on
# the login node, so do not source this when merely *submitting* jobs.

export PROJECT_DIR="${PROJECT_DIR:-/path/to/projects/rino}"
export USER_DATA_ROOT="${USER_DATA_ROOT:-/path/to/user_data/rino}"
export RINO_DATA_DIR="${RINO_DATA_DIR:-${USER_DATA_ROOT}/data}"
export RINO_OUTPUT_DIR="${RINO_OUTPUT_DIR:-${USER_DATA_ROOT}/work_dirs/rino_eval_dirs}"
export RINO_MODEL_CACHE_DIR="${RINO_MODEL_CACHE_DIR:-${RINO_DATA_DIR}/model_cache}"

# Hugging Face caches -> shared user_data (override ~/.bashrc node-local paths).
export HF_HOME="${RINO_DATA_DIR}/hf_home"
export HF_DATASETS_CACHE="${RINO_DATA_DIR}/huggingface_datasets"
export HF_HUB_CACHE="${RINO_DATA_DIR}/hf_models"
export MPLCONFIGDIR="${RINO_DATA_DIR}/matplotlib"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# Authenticate to the HF Hub so downloads are not throttled by the anonymous
# per-IP rate limit. Read the user's existing token at runtime rather than
# hard-coding the secret into the repo. (HF_HOME above does not carry it, since
# it points at the project cache, not the user's ~/.hf_cache.)
if [[ -z "${HF_TOKEN:-}" ]]; then
  for _tok in \
    /path/to/user_data/.hf_cache/token \
    "${HOME}/.cache/huggingface/token" \
    "${HOME}/.huggingface/token"; do
    if [[ -f "${_tok}" ]]; then
      HF_TOKEN="$(tr -d '\n\r' < "${_tok}")"
      export HF_TOKEN
      break
    fi
  done
fi
export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN:-}"

# Once the model + dataset are cached, RINO_OFFLINE=1 makes fleet jobs avoid all
# Hub API calls (no rate-limit risk across many concurrent shards). Do NOT set
# this for the warmup/download job.
if [[ -n "${RINO_OFFLINE:-}" ]]; then
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

mkdir -p \
  "${HF_HOME}" \
  "${HF_DATASETS_CACHE}" \
  "${HF_HUB_CACHE}" \
  "${MPLCONFIGDIR}" \
  "${RINO_MODEL_CACHE_DIR}" \
  "${RINO_OUTPUT_DIR}"
