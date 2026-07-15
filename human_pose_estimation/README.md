# Human Pose — zero-shot, image-edit model

Zero-shot 2D human-pose estimation by prompting an image-edit model to repaint a
person crop as an **OpenPose-style colored skeleton**, then decoding COCO-17
keypoints back out of that image. Editors do not reproduce a fixed color palette
reliably, so decoding is **color-agnostic**: detect joint candidates as peaks of
the foreground distance transform, label the 12 body joints by ICP-refined
Hungarian matching to a canonical upright template (scale+translation only — no
rotation, so the skeleton can't flip), and place the 5 head joints from a fine
local detection. Top-down: each person is cropped by its GT bbox and letterboxed
into a fixed 512×768 canvas.

## Required data

COCO val2017 (person keypoints). Each non-crowd person with ≥8 visible keypoints
becomes one cropped sample.

## Run

`DATA_ROOT` is required (scripts fail fast if unset):

```bash
export DATA_ROOT=/path/to/coco
bash evaluate/launch.sh          # full run on 8 GPUs (default: longcat)
```

Swap editor via `BACKEND=longcat|qwen|firered` with a matching `MODEL=<hf-id>`
(Qwen / FireRed use 40 steps, cfg 4.0).
