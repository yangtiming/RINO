#!/usr/bin/env python3
"""Recompute 10-cat coarse metrics from cached hier preds (no GPU)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(ROOT))

import dataset as D  # noqa: E402

import metrics as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ade20k", choices=["cityscapes", "ade20k"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True, help="run output dir with pred/ and pred_coarse/")
    ap.add_argument("--subset-file", default=None)
    args = ap.parse_args()

    D.configure(args.dataset)
    import data  # noqa: E402
    from run import _attach_coarse_counts, _build_result_dict  # noqa: E402
    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "pred"
    coarse_dir = out_dir / "pred_coarse"
    if not pred_dir.is_dir():
        raise SystemExit(f"missing {pred_dir}")
    if not coarse_dir.is_dir():
        raise SystemExit(f"missing {coarse_dir}")

    pairs = data.discover(args.data)
    if args.subset_file:
        subset = json.loads(Path(args.subset_file).read_text(encoding="utf-8"))
        indices = list(subset["indices"])
    else:
        indices = sorted(
            int(p.stem) for p in pred_dir.glob("*.npy") if p.stem.isdigit()
        )

    rows = []
    for idx in indices:
        pred_path = pred_dir / f"{idx:04d}.npy"
        coarse_path = coarse_dir / f"{idx:04d}.npy"
        if not pred_path.exists() or not coarse_path.exists():
            continue
        import numpy as np

        pred = np.load(pred_path)
        pred7 = np.load(coarse_path)
        _, gt = data.load(pairs[idx])
        c = M.counts(pred, gt)
        if c:
            _attach_coarse_counts(c, pred, pred7, gt)
            rows.append(c)

    results_path = out_dir / "results.json"
    meta = {}
    if results_path.exists():
        meta = json.loads(results_path.read_text()).get("meta", {})
    meta["n_samples"] = len(rows)
    res = _build_result_dict(rows, meta)
    results_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    fine = res["segmentation"]
    print(f"fine (150-cls):      mIoU={fine['miou']:.4f}  PA={fine['pixel_accuracy']:.4f}")
    if "coarse_segmentation" in res:
        c = res["coarse_segmentation"]
        print(f"coarse pass (10-cat): mIoU={c['miou']:.4f}  PA={c['pixel_accuracy']:.4f}")
    if "coarse_from_fine" in res:
        c = res["coarse_from_fine"]
        print(f"coarse from fine:    mIoU={c['miou']:.4f}  PA={c['pixel_accuracy']:.4f}")
    print(f"updated -> {results_path}")


if __name__ == "__main__":
    main()
