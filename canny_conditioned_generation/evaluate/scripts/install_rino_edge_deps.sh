#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/path/to/projects/rino}"
ENV_NAME="${ENV_NAME:-rino_edge}"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME}"
cd "${PROJECT_DIR}"

python -m pip install -r requirements-rino-edge.txt
