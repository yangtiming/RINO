# Instance Segmentation — SA-Co/Gold

Zero-shot instance segmentation by prompting an image-edit model to paint
every instance of a noun-phrase a distinct solid colour against pure black,
then decoding the coloured output back to instance masks and scoring with
the official SAM 3 metrics (`pmF1`, `cgF1`, `IL_MCC`).

## Required data

SA-Co/Gold, attributes split (gated — access requested on Hugging Face).

## Run

All scripts require `DATA_ROOT` (they fail fast if not set):

```bash
export DATA_ROOT=/path/to/SACo-Gold
bash evaluate/run_full_3models.sh          # qwen → firered → longcat on attributes-a, 8 GPUs
```

Run a single editor with `BACKEND=qwen MODEL=<hf-id> bash evaluate/launch.sh`.
