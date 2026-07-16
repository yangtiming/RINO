# Semantic-Segmentation-Map Conditioned Image Generation — zero-shot, image-edit model

Zero-shot semantic-segmentation-map-to-image generation. The editor receives a
colour-coded semantic map as the RGB condition plus a natural-language caption,
and is prompted to synthesize a realistic RGB photo whose scene layout follows
the input segmentation. No segmentation encoder, ControlNet branch, or adapter
is added — the model only sees an RGB condition image and text.

Quality is measured with **FID** (image quality vs real validation images) and
**CLIPScore** (text-alignment vs the input caption).

## Reproduce

```bash
cd tasks/semantic_map_conditioned_generation

# Multi-GPU launcher (ADE20K)
PYTHON=python DATA=/path/to/Captioned_ADE20K \
  MODEL=Qwen/Qwen-Image-Edit-2511 BACKEND=qwen \
  STEPS=40 CFG=4.0 INDEX="0-999" N_GPUS=8 \
  bash evaluate/launch.sh
```

Swap `MODEL` and `BACKEND` to run FireRed
(`FireRedTeam/FireRed-Image-Edit-1.1`, `--backend firered`) or LongCat
(`meituan-longcat/LongCat-Image-Edit`, `--backend longcat`).

## Data

Evaluation uses the Captioned_ADE20K and Captioned_COCOStuff validation sets.
