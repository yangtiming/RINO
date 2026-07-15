#!/usr/bin/env bash
# One-shot: from cached pred/*.png to the paper's Table 1 row per editor.
#
# Prereqs (produced by Stage 2, i.e. run.py / launch.sh):
#   output/qwen_full_humanart/pred/*.png     (4750 images)
#   output/firered_full_humanart/pred/*.png  (4750)
#   output/longcat_full_humanart/pred/*.png  (4750)
#
# Requires:
#   MAIN_PY   : main .venv (torch 2.x + diffusers + torchmetrics 1.9)
#   MMP_PY    : hpg_mmpose env  (torch 1.12 + mmpose 0.29 + mmcv-full 1.7)
#   POSE_CKPT : higherhrnet_w48_humanart_512x512_udp.pth
#
# Emits final LaTeX rows to stdout.
set -euo pipefail
cd "$(dirname "$0")/.."

MAIN_PY=${MAIN_PY:-/path/to/RINO/.venv/bin/python}
MMP_PY=${MMP_PY:-/path/to/miniforge3/envs/hpg_mmpose/bin/python}
POSE_CKPT=${POSE_CKPT:-third_party/HumanSD/humansd_data/checkpoints/higherhrnet_w48_humanart_512x512_udp.pth}
DATA_ROOT=${DATA_ROOT:-/path/to/dataset/HumanArt}
LABELS=${LABELS:-qwen firered longcat}   # space-separated
LD=${LD:-/path/to/miniforge3/envs/hpg_mmpose/lib/python3.8/site-packages/torch/lib}

echo "=== Stage 3a: pose accuracy + CLIP (mmpose env) ==="
for L in $LABELS; do
  OUT=output/${L}_full_humanart
  RES=$OUT/results_official_v2.json
  if [ -f "$RES" ]; then
    echo "  [$L] $RES already exists — skipping"
    continue
  fi
  LD_LIBRARY_PATH="$LD:${LD_LIBRARY_PATH:-}" \
    "$MMP_PY" evaluate/eval_official.py \
      --pred-dir "$OUT/pred" \
      --data "$DATA_ROOT" \
      --pose-ckpt "$POSE_CKPT" \
      --device cuda:0 \
      --out "$RES"
done

echo
echo "=== Stage 3b: paper FID/KID via Stable-Pose's QualityMetrics (main env) ==="
PRED_ARGS=""; LABEL_ARGS=""
for L in $LABELS; do
  PRED_ARGS="$PRED_ARGS --pred output/${L}_full_humanart/pred"
  LABEL_ARGS="$LABEL_ARGS $L"
done
"$MAIN_PY" evaluate/_experiments/_run_stablepose_eval_quality.py \
  --data "$DATA_ROOT" $PRED_ARGS --labels $LABEL_ARGS \
  --device cuda:0 \
  --out output/_stablepose_quality_table.json

echo
echo "=== Assemble paper Table 1 rows ==="
"$MAIN_PY" evaluate/make_paper_table.py \
  --labels "$(echo $LABELS | tr ' ' ',')" \
  --display-names "Qwen-Image-Edit-2511,FireRed-Image-Edit-1.0,LongCat-Image-Edit"
