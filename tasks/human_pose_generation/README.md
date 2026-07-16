# Human Pose Generation — zero-shot, image-edit model

Zero-shot **pose-conditioned image generation** by prompting an image-edit model
with an **OpenPose-style coloured skeleton** rendered from GT keypoints plus
the sample's caption. The editor's output PNG is scored with the **exact**
Stable-Pose (NeurIPS 2024) Table 1 protocol (AP / CAP / PCE + FID / KID / CLIP),
so results slot directly beside the published baseline rows. Use the per-batch
protocol (`--batch-size 4`) to stay apples-to-apples with those baselines.

## Prerequisites

**1. Data.** The Human-Art validation set (images + pose annotations).
The Stable-Pose `val_jsons` split manifest is also required.

**2. HigherHRNet pose checkpoint** (used by Stage 3): the HigherHRNet-w48
Human-Art checkpoint.

**3. Two Python environments** (generation and metrics have incompatible pins):
Env A `torch>=2.4, diffusers>=0.30, transformers>=4.46, torchmetrics>=1.9`;
Env B `torch==1.12.1+cu113, mmpose==0.29.0, mmcv-full==1.7.0, numpy<1.24`.

## Run

```bash
export DATA_ROOT=/path/to/HumanArt

# Stage 2 — editor inference (8 GPUs, default qwen)
bash evaluate/launch.sh

# Stage 3 — metrics + LaTeX rows (given cached output/<backend>_full_humanart/pred/)
export POSE_CKPT=third_party/HumanSD/humansd_data/checkpoints/higherhrnet_w48_humanart_512x512_udp.pth
export MMP_PY=/path/to/hpg_mmpose/bin/python     # Env B
bash evaluate/reproduce_paper_table.sh
```

Swap editor via `BACKEND=qwen|longcat|firered` with a matching `MODEL=<hf-id>`
(LongCat uses 50 steps, cfg 4.5).
