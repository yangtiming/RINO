"""Merge sharded COCO per-class preds: re-decode all cached PNGs + AP.

Each query was cached at ``pred/<image_id>__<class_slug>.png``. We re-walk all
cached predictions, reload the COCO GT, decode + score in one pool.

    python evaluate/merge_perclass_coco.py \\
        --data $DATA_ROOT \\
        --output output/Qwen-Image-Edit-2511_detection_perclass_coco
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import codec  # noqa: E402
import data_coco as data  # noqa: E402
import metrics_coco as M  # noqa: E402
from palette_coco import COCO_CLASSES  # noqa: E402


_SLUG_TO_IDX = {
    "".join(c if c.isalnum() else "_" for c in name): i
    for i, name in enumerate(COCO_CLASSES)
}
_PAT = re.compile(r"^(\d{12})__(.+)\.png$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-area", type=int, default=500)
    ap.add_argument("--uniform-sample", type=int, default=None,
                    help="if set, only count predictions on uniform_sample image_ids "
                         "(matches what run_perclass_coco.py picked).")
    args = ap.parse_args()

    out_dir = Path(args.output)
    pred_dir = out_dir / "pred"
    samples = data.discover(args.data, split=args.split)
    if args.uniform_sample is not None:
        import numpy as np
        keep_idx = np.linspace(0, len(samples) - 1, args.uniform_sample, dtype=int)
        samples = [samples[i] for i in keep_idx]
        print(f"uniform-sample={args.uniform_sample} -> keep {len(samples)} images")
    by_id = {s[1]: s for s in samples}
    print(f"discovered {len(samples)} COCO images")

    queries_by_img: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for f in pred_dir.iterdir():
        m = _PAT.match(f.name)
        if not m:
            continue
        img_id = int(m.group(1))
        slug = m.group(2)
        if slug not in _SLUG_TO_IDX:
            continue
        queries_by_img[img_id].append((_SLUG_TO_IDX[slug], slug))
    print(f"merging {len(queries_by_img)} images, "
          f"{sum(len(v) for v in queries_by_img.values())} (image, class) queries")

    eval_samples = []
    for img_id, cls_list in sorted(queries_by_img.items()):
        if img_id not in by_id:
            continue
        image, (h, w), gt = data.load(by_id[img_id])
        if not gt:
            continue
        gt_count: dict[int, int] = {}
        for gc, _, _, crowd in gt:
            if crowd:
                continue
            gt_count[gc] = gt_count.get(gc, 0) + 1
        all_preds = []
        for c, slug in cls_list:
            png = pred_dir / f"{img_id:012d}__{slug}.png"
            gen = Image.open(png).convert("RGB")
            for mask, bb, score in codec.decode_binary_open(
                gen, (h, w), v_thr=80, erosion_iters=1,
                dilation_iters=1, min_area=args.min_area,
            ):
                all_preds.append((c, mask, bb, score))
        eval_samples.append({
            "pred_boxes": [(c, bb, sc) for c, _, bb, sc in all_preds],
            "pred_masks": [(c, m, sc) for c, m, _, sc in all_preds],
            "gt_boxes": [(c, bb, crowd) for c, _, bb, crowd in gt],
            "gt_masks": [(c, m, crowd) for c, m, _, crowd in gt],
        })

    res = M.evaluate(eval_samples)
    res["meta"] = {
        "data": args.data, "split": args.split, "n_samples": len(eval_samples),
        "n_queries": sum(len(v) for v in queries_by_img.values()),
        "min_area": args.min_area,
        "source": "merged per-class cached pred PNGs (COCO)",
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(f"saved -> {out_dir / 'results.json'}")
    print(f"BOX   AP50={res['box']['ap50']:.4f}  AP={res['box']['ap']:.4f}  "
          f"({res['box']['n_classes_with_support']} classes)")
    print(f"MASK  AP50={res['mask']['ap50']:.4f}  AP={res['mask']['ap']:.4f}  "
          f"({res['mask']['n_classes_with_support']} classes)")


if __name__ == "__main__":
    main()
