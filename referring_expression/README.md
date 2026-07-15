# Referring Expression — RefCOCOg UMD val

Zero-shot referring expression comprehension (REC, bbox) + segmentation
(RES, mask) by prompting an image-edit model to **paint the referent solid
red, keep every other pixel unchanged**. The decoder diffs the edited image
against the original, takes the largest changed CC, and uses it as the mask
+ its tight axis-aligned bbox.

## Required data

RefCOCOg (UMD split), validation annotations.
Images: COCO 2014 train2014 (RefCOCOg references COCO 2014).

## Run

```bash
export DATA_ROOT=/path/to/refcocog_umd
export IMAGES_DIR=/path/to/coco_2014/train2014
bash evaluate/run_full_3models.sh          # qwen → longcat → firered, 8 GPUs
```

Run a single editor with `N_GPUS=8 BACKEND=qwen MODEL=<hf-id> bash evaluate/launch.sh`,
then merge shards with `python evaluate/merge.py output/<run>/`.
