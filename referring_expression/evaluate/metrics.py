"""Referring-expression metrics.

Two parallel blocks computed from the same predictions:

    REC (referring-expression comprehension, bbox)
        Acc@0.5      fraction of expressions whose pred bbox IoU vs GT >= 0.5
        Acc@0.7      ditto at 0.7
        mean_IoU     mean bbox IoU over all expressions (missed pred = 0)

    RES (referring-expression segmentation, mask)
        oIoU         sum(intersection) / sum(union) over all expressions
        mIoU         mean per-expression mask IoU (missed pred = 0)
        Acc@0.5      fraction with mask IoU >= 0.5

A missed prediction (decoder returned ``None`` or no overlap) contributes
zero IoU. ``samples`` is a list of dicts produced by ``run.py``::

    {
        "gt_box":   (x0, y0, x1, y1),
        "gt_mask":  np.ndarray[bool],  # may be None to skip RES
        "pred_box": (x0, y0, x1, y1) or None,
        "pred_mask": np.ndarray[bool] or None,
    }
"""

from __future__ import annotations

import numpy as np


def _iou_box(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw = max(0, ix1 - ix0 + 1)
    ih = max(0, iy1 - iy0 + 1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax1 - ax0 + 1) * max(0, ay1 - ay0 + 1)
    area_b = max(0, bx1 - bx0 + 1) * max(0, by1 - by0 + 1)
    union = area_a + area_b - inter
    return float(inter / max(union, 1))


def _iou_mask(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0, 0, 0
    return float(inter / union), inter, union


def evaluate(samples: list[dict]) -> dict:
    if not samples:
        return {
            "rec": {"acc@0.5": 0.0, "acc@0.7": 0.0, "mean_iou": 0.0, "n": 0,
                    "n_missed": 0},
            "res": {"oiou": 0.0, "miou": 0.0, "acc@0.5": 0.0, "n": 0,
                    "n_missed": 0},
        }

    box_ious: list[float] = []
    n_missed_box = 0
    for s in samples:
        if s.get("pred_box") is None:
            box_ious.append(0.0)
            n_missed_box += 1
            continue
        box_ious.append(_iou_box(s["pred_box"], s["gt_box"]))
    box_ious_arr = np.asarray(box_ious, dtype=np.float64)
    rec = {
        "acc@0.5": float((box_ious_arr >= 0.5).mean()),
        "acc@0.7": float((box_ious_arr >= 0.7).mean()),
        "mean_iou": float(box_ious_arr.mean()),
        "n": int(box_ious_arr.size),
        "n_missed": n_missed_box,
    }

    # RES is only meaningful when GT masks are available.
    have_mask = [s for s in samples if s.get("gt_mask") is not None]
    if not have_mask:
        res = {"oiou": 0.0, "miou": 0.0, "acc@0.5": 0.0, "n": 0, "n_missed": 0}
        return {"rec": rec, "res": res}

    mask_ious: list[float] = []
    total_inter = 0
    total_union = 0
    n_missed_mask = 0
    for s in have_mask:
        gt = s["gt_mask"]
        pred = s.get("pred_mask")
        if pred is None:
            mask_ious.append(0.0)
            total_union += int(gt.sum())
            n_missed_mask += 1
            continue
        if pred.shape != gt.shape:
            raise ValueError(
                f"pred/gt mask shape mismatch: {pred.shape} vs {gt.shape}"
            )
        iou, inter, union = _iou_mask(pred, gt)
        mask_ious.append(iou)
        total_inter += inter
        total_union += union
    mask_ious_arr = np.asarray(mask_ious, dtype=np.float64)
    res = {
        "oiou": float(total_inter / total_union) if total_union > 0 else 0.0,
        "miou": float(mask_ious_arr.mean()),
        "acc@0.5": float((mask_ious_arr >= 0.5).mean()),
        "n": int(mask_ious_arr.size),
        "n_missed": n_missed_mask,
        # Cumulative totals so a sharded run can recover the true cIoU as
        # sum(inter)/sum(union) by summing across shards.
        "total_inter": int(total_inter),
        "total_union": int(total_union),
    }
    return {"rec": rec, "res": res}
