# Instance-Map Conditioned Image Generation — zero-shot, image-edit model

Zero-shot instance-layout-to-image generation on COCO2017 validation. The
runner reads COCO instance annotations, paints each instance's mask (or bbox
outline) in a distinct colour into a control map, prompts a pretrained image
editor with the RGB control + COCO caption + object list, and asks the model
to synthesize a realistic RGB photo whose instances match the input layout.
No segmentation encoder, ControlNet branch, or adapter is added.

Quality is measured with **FID** (image quality vs real COCO val images) and
**CLIPScore** (text-alignment vs the COCO caption). Instance layout fidelity
is scored downstream via the InstanceDiffusion evaluation protocol.

## Reproduce

```bash
cd tasks/instance_map_conditioned_generation

# Full sharded run (4952 val images × 8 GPUs)
PYTHON=python MODEL=Qwen/Qwen-Image-Edit-2511 BACKEND=qwen \
  STEPS=40 CFG=4.0 N_GPUS=8 STYLE=mask RESOLUTION=original \
  ANN=/path/to/coco2017/annotations/instances_val2017.json \
  CAP=/path/to/coco2017/annotations/captions_val2017.json \
  IMG_DIR=/path/to/coco2017/images/val2017 \
  bash evaluate/launch.sh
```

Swap `MODEL` and `BACKEND` to run FireRed
(`FireRedTeam/FireRed-Image-Edit-1.1`, `--backend firered`) or LongCat
(`meituan-longcat/LongCat-Image-Edit`, `--backend longcat`).

## Data

COCO2017 validation (instance + caption annotations, images).
