# Surface Normals — zero-shot, image-edit model

Zero-shot surface-normal estimation by prompting an image-edit model to repaint
the scene as a standard normal map (RGB ↔ orientation), decoding the colours
back to unit normals, then scoring angular error. The exact axis/sign
convention a model emits is unknown, so evaluation **auto-calibrates** it: it
searches the 48 valid conventions (6 axis permutations × 8 sign flips) on a few
images, keeps the lowest-error one, and scores every image under it.

## Prompts

Each (model, dataset) uses a specific prompt. Point `PROMPT` at the matching file:

| Prompt file                  | Used by                                         |
|------------------------------|-------------------------------------------------|
| `evaluate/prompt.txt`        | Qwen (NYUv2, iBims) · FireRed (iBims)           |
| `evaluate/prompt_ngeom.txt`  | FireRed (NYUv2) — explicit color-convention prompt |

## Required data

Evaluated on NYUv2, iBims-1, and DIODE-indoor.
The DSINE baseline additionally needs its own checkpoint.

## Run

`DATA_ROOT` is required (scripts fail fast if unset):

```bash
export DATA_ROOT=/path/to/nyuv2
bash evaluate/launch.sh          # full run on 8 GPUs (default: qwen)
```

Swap editor via `BACKEND=qwen|firered` with a matching `MODEL=<hf-id>`; point
`PROMPT` at the per-model prompt above.
