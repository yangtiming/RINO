"""Compute ControlNet++-style depth RMSE for a completed depth-control run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def read_samples(run_dir: Path) -> list[dict]:
    merged = run_dir / "results.json"
    if merged.exists():
        return json.loads(merged.read_text()).get("samples", [])
    samples = []
    for path in sorted(run_dir.glob("results_shard*.json")):
        if "_part" in path.name:
            continue
        samples.extend(json.loads(path.read_text()).get("samples", []))
    return sorted(samples, key=lambda row: row["index"])


def shard(items: list[dict], shard_id: int, n_shards: int) -> list[dict]:
    if n_shards < 1:
        raise ValueError("--sample-n-shards must be >= 1")
    if shard_id < 0 or shard_id >= n_shards:
        raise ValueError("--sample-shard-id must be in [0, sample_n_shards)")
    return items[shard_id::n_shards]


def label_to_luma(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    denom = float(arr.max() - arr.min())
    if denom > 0:
        arr = (arr - arr.min()) / denom * 255.0
    else:
        arr = np.zeros_like(arr)
    image = Image.fromarray(arr.clip(0, 255).astype("uint8")).convert("L")
    return torch.from_numpy(np.asarray(image, dtype=np.float32))


def pred_to_luma(pred: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    pred = pred.detach().float().cpu()
    denom = float(pred.max())
    if denom > 0:
        pred = pred / denom
    image = Image.fromarray((pred.numpy() * 255.0).clip(0, 255).astype("uint8"))
    if image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(image.convert("L"), dtype=np.float32))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-shard-id", type=int, default=0)
    parser.add_argument("--sample-n-shards", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from transformers import DPTForDepthEstimation, DPTImageProcessor

    run_dir = Path(args.run_dir)
    all_samples = read_samples(run_dir)
    samples = shard(all_samples, args.sample_shard_id, args.sample_n_shards)
    processor = DPTImageProcessor.from_pretrained("Intel/dpt-large")
    model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large").to(args.device).eval()

    rmses = []
    with torch.inference_mode():
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start : start + args.batch_size]
            images = [Image.open(row["generated"]).convert("RGB") for row in batch]
            inputs = processor(images=images, return_tensors="pt").to(args.device)
            preds = model(**inputs).predicted_depth
            for pred, row in zip(preds, batch):
                name = f"{row['index']:06d}.png"
                cond_path = run_dir / "condition" / name
                label = label_to_luma(cond_path)
                pred_luma = pred_to_luma(pred, label.shape[::-1])
                rmses.append(float(torch.sqrt(F.mse_loss(pred_luma, label)).item()))

    payload = {
        "run_dir": str(run_dir),
        "n_samples": len(samples),
        "total_samples": len(all_samples),
        "sample_shard_id": args.sample_shard_id,
        "sample_n_shards": args.sample_n_shards,
        "controlnet_depth_rmse_255": float(np.mean(rmses)) if rmses else float("nan"),
    }
    output = args.output
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
