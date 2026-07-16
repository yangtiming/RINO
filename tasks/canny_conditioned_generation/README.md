# Canny-Conditioned Image Generation — zero-shot, image-edit model

Zero-shot Canny-map-to-image generation. The editor receives a Canny edge map
(white edges on black background) as the RGB condition plus a natural-language
caption, and is prompted to synthesize a realistic RGB photo whose boundaries
and layout follow the input edges. No ControlNet branch, edge encoder, or
adapter is added — the model only sees an RGB condition image and text.

Evaluation follows the **ControlNet++** protocol so numbers are directly
comparable to the ControlNet / ControlNet++ paper rows:

- **Canny F1** — Canny (`cv2.Canny(100,200)`) re-extracted from the generated
  image is compared per-pixel against the input condition.
- **FID** — clean-FID vs real validation images.
- **CLIPScore** — text-alignment vs the input caption.

## Reproduce

```bash
cd tasks/canny_conditioned_generation

# Full canny run (5000 samples × 8 GPUs)
PYTHON=python MODEL_ID=Qwen/Qwen-Image-Edit-2511 TASK=canny \
  STEPS=50 CFG=4.0 N_GPUS=8 OUT=output bash evaluate/launch.sh
```

Swap `MODEL_ID` for `meituan-longcat/LongCat-Image-Edit` or
`FireRedTeam/FireRed-Image-Edit-1.0` to run the other editors.

## Data

MultiGen-20M canny evaluation validation split (5000 samples).
