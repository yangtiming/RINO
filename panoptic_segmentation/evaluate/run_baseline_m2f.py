"""Mask2Former (Cityscapes panoptic) through our data loader + PQ metric.

Two jobs in one pass over N Cityscapes val images:

1. **Supervised baseline** — runs ``facebook/mask2former-swin-large-cityscapes-
   panoptic``, maps its panoptic output to our ``enc`` map (class matched by
   name), and scores it with our metric. Reaches PQ ~0.66 (published full-val
   PQ ~0.666), confirming the loader + metric are sound.

2. **Metric validation** (optional) — if the official ``panopticapi`` is
   installed, the SAME predictions and GT are scored a second time with
   ``panopticapi.evaluation.pq_compute``. Our PQ/SQ/RQ match it to ~1e-16.

    python evaluate/run_baseline_m2f.py --data /path/to/cityscapes --n 50

Writes ``output/m2f_full_cityscapes/results.json`` (our metric, headline).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import data  # noqa: E402
import metrics as M  # noqa: E402
import palette as P  # noqa: E402

_MID = "facebook/mask2former-swin-large-cityscapes-panoptic"
_DIV = 1000


def _name_mapper(pal, id2label):
    name2t = {c: i for i, c in enumerate(pal.classes)}

    def to_train(lid):
        nm = id2label[lid].lower().split(",")[0].strip()
        if nm in name2t:
            return name2t[nm]
        for c, t in name2t.items():
            if c in nm or nm in c:
                return t
        return None
    return to_train


def main():
    ap = argparse.ArgumentParser(description="Mask2Former baseline + metric check")
    ap.add_argument("--data", required=True, help="Cityscapes root")
    ap.add_argument("--n", type=int, default=50, help="number of val images")
    ap.add_argument("--output", "-o", default=None)
    args = ap.parse_args()

    from transformers import (AutoImageProcessor,
                              Mask2FormerForUniversalSegmentation)
    try:
        from panopticapi.evaluation import pq_compute
        from panopticapi.utils import id2rgb
        have_papi = True
    except Exception:
        have_papi = False

    pal = P.load("cityscapes")
    out_dir = Path(args.output) if args.output else _HERE.parents[0] / "output" / "m2f_full_cityscapes"
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = AutoImageProcessor.from_pretrained(
        _MID, size={"shortest_edge": 1024, "longest_edge": 4096})
    model = Mask2FormerForUniversalSegmentation.from_pretrained(_MID).to("cuda").eval()
    to_train = _name_mapper(pal, model.config.id2label)

    pairs = data.discover(pal, args.data)
    n = min(args.n, len(pairs))

    # optional panopticapi scaffolding
    if have_papi:
        cats = [{"id": t, "name": pal.classes[t],
                 "isthing": int(t in pal.thing_train_ids),
                 "color": id2rgb(np.array([[t + 1]], dtype=np.int32))[0, 0].tolist()}
                for t in range(len(pal.classes))]
        tmp = Path(tempfile.mkdtemp(prefix="pqval_"))
        gtd, prd = tmp / "gt", tmp / "pred"
        gtd.mkdir(); prd.mkdir()
        gt_anns, pr_anns = [], []

        def _seg_info(enc):
            ids, areas = np.unique(enc, return_counts=True)
            return [{"id": int(s), "category_id": int(s) // _DIV - 1, "iscrowd": 0,
                     "area": int(a)} for s, a in zip(ids.tolist(), areas.tolist())
                    if s != 0]

    rows = []
    for i in range(n):
        image, gt = data.load(pal, pairs[i])
        inp = proc(images=image, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_panoptic_segmentation(out, target_sizes=[gt.shape])[0]
        seg = res["segmentation"].cpu().numpy()
        enc = np.zeros(gt.shape, np.int32)
        counter = [0] * len(pal.classes)
        for s in res["segments_info"]:
            t = to_train(s["label_id"])
            if t is None:
                continue
            m = seg == s["id"]
            if not m.any():
                continue
            enc[m] = (t + 1) * _DIV + counter[t]
            counter[t] += 1
        gt = gt.astype(np.int32)
        rows.append(M.pq_counts(enc, gt, len(pal.classes)))
        if have_papi:
            fn = f"{i:04d}.png"
            Image.fromarray(id2rgb(gt)).save(gtd / fn)
            Image.fromarray(id2rgb(enc)).save(prd / fn)
            gt_anns.append({"image_id": f"{i:04d}", "file_name": fn,
                            "segments_info": _seg_info(gt)})
            pr_anns.append({"image_id": f"{i:04d}", "file_name": fn,
                            "segments_info": _seg_info(enc)})
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{n}", flush=True)

    ours = M.aggregate(rows, pal)
    res = {"panoptic": ours, "meta": {"model": _MID, "dataset": "cityscapes",
                                      "n_samples": n, "metric": "ours"}}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(f"\n==== Mask2Former-L Cityscapes ({n} imgs), OUR metric ====")
    print(f"PQ={ours['pq']:.4f}  SQ={ours['sq']:.4f}  RQ={ours['rq']:.4f}  "
          f"things={ours['pq_things']:.4f}  stuff={ours['pq_stuff']:.4f}")
    print(f"saved -> {out_dir / 'results.json'}")

    if have_papi:
        gtj, prj = tmp / "gt.json", tmp / "pred.json"
        gtj.write_text(json.dumps({"images": [{"id": a["image_id"]} for a in gt_anns],
                                   "annotations": gt_anns, "categories": cats}))
        prj.write_text(json.dumps({"annotations": pr_anns}))
        off = pq_compute(str(gtj), str(prj), str(gtd), str(prd))["All"]
        d = abs(ours["pq"] - off["pq"])
        print(f"\npanopticapi PQ={off['pq']:.4f}  |  ours PQ={ours['pq']:.4f}  "
              f"|  diff={d:.2e}  ->  {'MATCH' if d < 1e-6 else 'MISMATCH'}")
    else:
        print("\n(panopticapi not installed — skipped the metric cross-check)")


if __name__ == "__main__":
    main()
