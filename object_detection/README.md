# Object Detection — COCO val2017 (per-class protocol)

Zero-shot detection + instance segmentation by prompting an image-edit model
to paint **all instances of one class at a time** a solid colour, then
decoding the coloured mask back to instance masks and bboxes. We score with
COCO-style AP / AP50 on both BOX and MASK over 80 classes.

## Required data

COCO val2017 (images + instance annotations).

## Run

```bash
export DATA_ROOT=/path/to/coco_2017

# run one editor on 8 GPUs
N_GPUS=8 BACKEND=qwen MODEL=Qwen/Qwen-Image-Edit-2511 bash evaluate/launch.sh

# merge shard caches + compute final AP
python evaluate/merge_perclass_coco.py --data $DATA_ROOT \
  --output output/${BACKEND}_detection_perclass_coco
```

Swap editor via `BACKEND=qwen|firered|longcat` with a matching `MODEL=<hf-id>`.
