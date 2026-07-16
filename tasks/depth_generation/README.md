# Depth-Conditioned Image Generation — zero-shot, image-edit model

Zero-shot depth-map-to-image generation. The editor receives a grayscale depth
map (near = bright, far = dark) as the RGB condition plus a natural-language
caption, and is prompted to synthesize a realistic RGB photo whose scene
layout follows the input depth map. No task-specific encoder, ControlNet
branch, or adapter is added — the model only sees an RGB condition image and
text.

Quality is measured three ways:

- **RMSE-255** — DPT-Large depth re-extracted from the generated image is
  compared against the input depth condition (ControlNet++ protocol).
- **FID** — image quality vs real validation images.
- **CLIPScore** — text-alignment vs the input caption.

## Reproduce

```bash
cd tasks/depth_generation

# Full run (5000 samples × 8 GPUs)
PY=python MODEL=Qwen/Qwen-Image-Edit-2511 BACKEND=qwen \
  STEPS=40 CFG=4.0 MAX_SAMPLES=5000 N_GPUS=8 \
  OUTPUT=output RESOLUTION=512 \
  bash evaluate/launch.sh --prompt-style short_quality --save-inputs

# Score existing runs
python evaluate/score.py --run-dir output/<run_name>
```

Swap `MODEL` and `BACKEND` to run FireRed (`FireRedTeam/FireRed-Image-Edit-1.0`,
`--backend firered`) or LongCat (`meituan-longcat/LongCat-Image-Edit`,
`--backend longcat`) under the same command.

## Data

MultiGen-20M depth evaluation validation split (5000 samples).
