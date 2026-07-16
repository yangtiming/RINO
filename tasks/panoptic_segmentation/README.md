# Panoptic Segmentation — zero-shot, image-edit model

Zero-shot panoptic segmentation by prompting an image-edit model **once** per
image: it paints every region a flat colour (a named colour per class), then a
nearest-colour decoder turns the generated RGB into a per-pixel class map, splits
each *thing* class into connected components and keeps each *stuff* class as one
segment, and scores the result with **Panoptic Quality (PQ)**.

The PQ implementation is validated against the official `panopticapi`: on
Mask2Former Cityscapes predictions our PQ/SQ/RQ match it to ~1e-16
(`evaluate/run_baseline_m2f.py`).

Only the classes present in an image are named in the prompt (the standard
zero-shot oracle-class protocol). Cityscapes' 19 classes each get a fixed
distinct colour; ADE20K (150) and COCO (133) have too many classes to name, so
each *present* class is assigned a colour from a shared pool **per image**.

## Required data

The Cityscapes, ADE20K, and COCO validation sets. The dataset is auto-detected
from the directory shape (override with `DATASET`).

## Run

All scripts require `DATA_ROOT` (they fail fast if unset):

```bash
export DATA_ROOT=/path/to/cityscapes
bash evaluate/launch.sh          # full run on 8 GPUs (default: qwen, dataset auto-detected)
```

Swap editor/dataset via `BACKEND=qwen|firered|longcat MODEL=<hf-id>` and
`DATA_ROOT=/path/to/{cityscapes,ade20k,coco}`.
