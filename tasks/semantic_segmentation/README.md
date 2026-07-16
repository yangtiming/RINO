# Semantic Segmentation — zero-shot, image-edit model

Zero-shot RGB → RGB semantic segmentation on **Cityscapes**, **ADE20K**,
and **Pascal VOC** with three image editors (**Qwen**, **LongCat**, **FireRed**).
The editor repaints the scene using a per-class colour palette; a
nearest-colour decoder maps generated RGB back to a train-id label map, and
metrics are the standard per-class + global mIoU + pixel accuracy.

Optional passes:
- **`--hierarchical`** — coarse super-category pass then a fine per-category
  pass, fused (helps on 150-class ADE20K).
- **`--refine`** — mode-filter + small-blob removal post-decode.
- **`--ensemble`** — majority-vote across multiple inference seeds.
- **`--decode-mode {rgb,lab,lab_adapt}`** — colour space for nearest-colour
  matching.

## Required data

Cityscapes, ADE20K, and Pascal VOC validation sets.

## Reproduce

```bash
cd tasks/semantic_segmentation

# Cityscapes val — Qwen, 8 GPUs sharded
BACKEND=qwen MODEL=Qwen/Qwen-Image-Edit-2511 \
  DATA=$DATA_ROOT/cityscapes STEPS=40 N_GPUS=8 bash evaluate/launch.sh

# ADE20K (add --hierarchical --refine) / Pascal VOC (--dataset voc --refine)
BACKEND=qwen DATA=$DATA_ROOT/ade20k STEPS=12 N_GPUS=8 \
  bash evaluate/launch.sh --dataset ade20k --hierarchical --refine
```

Swap `BACKEND` (and matching `MODEL`) to run FireRed or LongCat under the
same command. Recommended steps per dataset: Qwen/FireRed 12–40, LongCat 50.
