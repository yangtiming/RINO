#!/usr/bin/env python3
"""Re-score the existing RINO canny generations with the ControlNet++ extractor.

The main run extracted canny with kornia(low=0.1, high=0.2). ControlNet++ reports
F1 using OpenCV cv2.Canny(100, 200). To make our number directly comparable, this
re-scores the ALREADY-GENERATED RGB images (no regeneration):

  * reference  = cv2.Canny(100,200) of real/<uid>.png           (GT image)
  * prediction = cv2.Canny(100,200) of images/group_g/<uid>.png (generated image)

Metric computation is identical to rino_edge_eval.compute_edge_metrics (same
torchmetrics objects, same per-uid stacking of the num_groups predictions, same
averaging) — ONLY the edge extractor changes. Outputs F1 (the paper's canny
metric) plus MS-SSIM / PSNR on the cv2 edge maps for our own record.

Supports --start-index/--max-samples for sharding; a single job over 5000 is fine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torchmetrics.classification import BinaryF1Score
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
from torchmetrics.image import PeakSignalNoiseRatio


def cv2_canny_tensor(path: Path, low: int, high: int, res: int, device: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, low, high)  # uint8 {0,255}
    return torch.from_numpy(edge).to(device).float()  # [H,W]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", required=True,
                    help="…/<prefix>_merged (has real/ and images/group_*/)")
    ap.add_argument("--num-groups", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--canny-low", type=int, default=100)
    ap.add_argument("--canny-high", type=int, default=200)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="path to write the result JSON")
    args = ap.parse_args()

    root = Path(args.merged_dir)
    real_dir = root / "real"
    uids = sorted((int(p.stem) for p in real_dir.glob("*.png") if p.stem.isdigit()))
    uids = [u for u in uids if u >= args.start_index]
    if args.max_samples is not None:
        uids = uids[: args.max_samples]

    dev = args.device
    ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(dev)
    f1 = BinaryF1Score().to(dev)

    sums = {"f1": 0.0, "ssim": 0.0, "psnr": 0.0}
    n = 0
    missing = 0
    for i, uid in enumerate(uids, 1):
        real_p = real_dir / f"{uid}.png"
        gen_ps = [root / "images" / f"group_{g}" / f"{uid}.png" for g in range(args.num_groups)]
        if not real_p.exists() or any(not p.exists() for p in gen_ps):
            missing += 1
            continue

        gt = cv2_canny_tensor(real_p, args.canny_low, args.canny_high, args.resolution, dev)
        gt = rearrange(gt, "h w -> 1 1 h w").repeat(args.num_groups, 1, 1, 1)  # [G,1,H,W]
        preds = [cv2_canny_tensor(p, args.canny_low, args.canny_high, args.resolution, dev) for p in gen_ps]
        pred = rearrange(torch.stack(preds), "b h w -> b 1 h w")  # [G,1,H,W]

        ssim.reset(); psnr.reset(); f1.reset()
        s = ssim((pred / 255.0).clip(0, 1), (gt / 255.0).clip(0, 1))
        p = psnr((pred / 255.0).clip(0, 1), (gt / 255.0).clip(0, 1))
        if torch.isinf(p):
            p = torch.tensor(100.0, device=dev)
        gtb = (gt == 255).long()
        pdb = (pred == 255).long()
        fv = f1(pdb.flatten(), gtb.flatten())

        sums["ssim"] += float(s.item())
        sums["psnr"] += float(p.item())
        sums["f1"] += float(fv.item())
        n += 1
        if i % 250 == 0:
            print(f"[{i}/{len(uids)}] running mean F1={sums['f1']/n:.4f} "
                  f"SSIM={sums['ssim']/n:.4f} PSNR={sums['psnr']/n:.3f}", flush=True)

    result = {
        "extractor": f"cv2.Canny({args.canny_low},{args.canny_high})",
        "Number of Samples": n,
        "Number of Groups": args.num_groups,
        "missing": missing,
        "start_index": args.start_index,
        "f1": sums["f1"] / n if n else None,
        "ssim": sums["ssim"] / n if n else None,
        "psnr": sums["psnr"] / n if n else None,
        # raw sums so shards can be combined by weighted mean (sum/total)
        "_sum_f1": sums["f1"], "_sum_ssim": sums["ssim"], "_sum_psnr": sums["psnr"],
    }
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, indent=2, sort_keys=True))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
