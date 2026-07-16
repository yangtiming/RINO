# Controllable Generation — zero-shot, image-edit model

Zero-shot RGB-condition-to-image generation. The editor receives a spatial
condition (grayscale depth map or RGB normal map) plus a natural-language
caption, and is prompted to synthesize a realistic RGB photo whose scene
layout follows the condition. No task-specific encoder, ControlNet branch, or
adapter is added — the model only sees an RGB condition image and text.

Quality is measured three ways:

- **RMSE-255** — DPT-Large depth re-extracted from the generated image is
  compared against the input depth condition (ControlNet++ protocol; depth
  task only).
- **FID** — image quality vs real validation images.
- **CLIPScore** — text-alignment vs the input caption.

The normal task is auxiliary / proxy (RGB normal-map condition derived from
the same MultiGen depth split).

## Reproduce

```bash
cd tasks/controllable_generation

# Full depth run (5000 samples × 8 GPUs)
PY=python MODEL=Qwen/Qwen-Image-Edit-2511 BACKEND=qwen TASK=depth \
  STEPS=40 CFG=4.0 MAX_SAMPLES=5000 N_GPUS=8 \
  OUTPUT=output RESOLUTION=512 \
  bash evaluate/launch.sh --prompt-style short_quality --save-inputs

# Score existing runs
python evaluate/score.py --run-dir output/<run_name>
```

Swap `TASK=depth` for `TASK=normal` to run the normal-condition variant.
Swap `MODEL` + `BACKEND` for `FireRedTeam/FireRed-Image-Edit-1.0` + `firered`
or `meituan-longcat/LongCat-Image-Edit` + `longcat` under the same command.

## Data

MultiGen-20M depth evaluation, validation split (5000 samples).
