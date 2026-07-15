# Bounding-Box Conditioned Image Generation — zero-shot, image-edit model

Zero-shot bounding-box-to-image generation on COCO2017 validation. The
pipeline renders each COCO image's annotated boxes + category names into a
512×512 RGB condition map, prompts a pretrained image editor with the RGB map
plus the COCO caption, and evaluates the generated image three ways:

- **Layout fidelity** — YOLOv8m re-detection + COCOeval AP50 / AR.
- **Image quality** — FID and KID against real COCO val images.
- **Text alignment** — CLIPScore against the COCO caption.

Model weights and COCO images are not included.

## Reproduce

Data prep (downloads COCO annotations + renders 512×512 box condition maps):

```bash
cd bbox_conditioned_generation
python evaluate/prepare_coco_bbox_eval_manifest.py --root .
```

Full sharded run, then merge + score:

```bash
ROOT=$(pwd) MODEL_ID=Qwen/Qwen-Image-Edit-2511 PIPELINE=qwen \
  MANIFEST=experiments/bbox_coco2017/official/manifest_coco2017_val_512_text_full.jsonl \
  OUT_BASE=output/qwen_2511_full_s40 STEPS=40 NUM_SHARDS=4 GPUS="0 1 2 3" \
  bash evaluate/launch.sh

python evaluate/merge_generation_results.py --out-base output/qwen_2511_full_s40
python evaluate/eval_coco_bbox_yolo.py --preds output/qwen_2511_full_s40/merged.jsonl \
  --gt experiments/bbox_coco2017/official/gt_coco2017_val_512_full.json
python evaluate/eval_generation_quality.py --preds output/qwen_2511_full_s40/merged.jsonl \
  --coco-root <path/to/coco2017>
```

Swap `MODEL_ID` / `PIPELINE` for FireRed or LongCat.

## Data

COCO2017 validation split — images with instance and caption annotations.
