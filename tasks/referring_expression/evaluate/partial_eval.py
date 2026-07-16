"""Compute metrics on the subset of expressions whose pred PNG is already
cached. Lets you sanity-check a long run mid-flight without waiting for any
shard to finish writing its results.json.

Read-only: doesn't touch the run, just decodes cached pred/<i>.png against
the corresponding GT mask and reports REC + RES over the completed subset.

Usage::

    python evaluate/partial_eval.py \\
        --data $DATA_ROOT \\
        --images-dir $IMAGES_DIR \\
        --pred-dir output/full_d1_paint_red/Qwen-Image-Edit-2511_referring_expression_refcocog_umd_val/pred \\
        --decoder diff --diff-thr 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parents[2]))

import codec  # noqa: E402
import data  # noqa: E402
import metrics as M  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--expressions", default="all", choices=["all", "first"])
    ap.add_argument("--decoder", default="diff", choices=["binary", "diff"])
    ap.add_argument("--diff-thr", type=int, default=40)
    ap.add_argument("--v-thr", type=int, default=128)
    ap.add_argument("--min-area", type=int, default=50)
    args = ap.parse_args()

    samples = data.discover(
        args.data, split=args.split, images_dir=args.images_dir,
        expressions=args.expressions,
    )

    pred_dir = Path(args.pred_dir)
    pred_paths = sorted(pred_dir.glob("*.png"))
    print(f"found {len(pred_paths)} cached pred PNGs in {pred_dir}")

    records = []
    for pp in pred_paths:
        try:
            idx = int(pp.stem)
        except ValueError:
            continue
        if idx >= len(samples):
            continue
        sample = samples[idx]
        image, (h, w), gt_mask, gt_bbox, _expr = data.load(sample)
        gen = Image.open(pp).convert("RGB")
        if args.decoder == "diff":
            out = codec.decode_diff(image, gen, (h, w),
                                    thr_l1=args.diff_thr, min_area=args.min_area)
        else:
            out = codec.decode(gen, (h, w), v_thr=args.v_thr,
                               min_area=args.min_area)
        if out is None:
            pred_mask, pred_box = None, None
        else:
            pred_mask, pred_box, _ = out
        records.append({
            "gt_box": gt_bbox, "gt_mask": gt_mask,
            "pred_box": pred_box, "pred_mask": pred_mask,
        })

    res = M.evaluate(records)
    print()
    print(f"PARTIAL (n={len(records)} / total 4896, "
          f"{100 * len(records) / 4896:.1f}%):")
    print(f"  REC  Acc@0.5={res['rec']['acc@0.5']:.4f}  "
          f"Acc@0.7={res['rec']['acc@0.7']:.4f}  "
          f"meanIoU={res['rec']['mean_iou']:.4f}  (missed={res['rec']['n_missed']})")
    print(f"  RES  cIoU={res['res']['oiou']:.4f}  "
          f"mIoU={res['res']['miou']:.4f}  "
          f"Acc@0.5={res['res']['acc@0.5']:.4f}  (missed={res['res']['n_missed']})")
    print(f"       total_inter={res['res']['total_inter']:,}  "
          f"total_union={res['res']['total_union']:,}")


if __name__ == "__main__":
    main()
