# Depth Estimation — zero-shot, image-edit model

Zero-shot monocular depth by prompting an image-edit model to repaint the
scene as a grayscale depth visualization (near = bright, far = dark), then
decoding luminance back to a relative-depth map and scoring with **copied
official metric code** (Marigold / MiDaS, see `evaluate/official/PROVENANCE.md`).

Prediction is disparity-like, so alignment is done in **disparity space** (the
MiDaS / Depth-Anything convention): `scale·pred + shift ≈ 1/gt` → invert →
δ/AbsRel/RMSE, with the dataset-standard crop (Eigen for NYU, Garg for KITTI,
mask-only for DIODE/iBims) and per-dataset `max_depth` cap.

## Prompts

Each (model, dataset) uses a specific prompt — indoor sets (NYUv2 / DIODE-indoor)
favour the indoor-context prompt, the rest a sharp-edge prompt. Point `PROMPT`
at the matching file:

| Prompt file                  | Used by                                           |
|------------------------------|---------------------------------------------------|
| `evaluate/prompt.txt`        | Qwen — all datasets                               |
| `evaluate/prompt_origctx.txt`| LongCat — NYUv2, DIODE-indoor (indoor-context)    |
| `evaluate/prompt_v4.txt`     | LongCat — KITTI-Eigen, DIODE-outdoor, iBims (sharp-edge) |

## Required data

NYUv2, KITTI (Eigen split), DIODE (indoor + outdoor), and iBims-1.

## Run

`DATA_ROOT` is required (scripts fail fast if unset):

```bash
export DATA_ROOT=/path/to/nyuv2
bash evaluate/launch.sh          # full run on 8 GPUs (default: qwen)
```

Swap editor via `BACKEND=qwen|longcat|firered` with a matching `MODEL=<hf-id>`.
