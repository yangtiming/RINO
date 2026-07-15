"""Dataset-level (global) mIoU and pixel accuracy.

Per image we accumulate raw intersection/union pixel counts per class; the IoU
is computed once over the whole-dataset totals (the standard Cityscapes
protocol), not averaged per image. This makes rare classes contribute correctly.
"""

from __future__ import annotations

import numpy as np

from palette import CLASSES, IGNORE

_N = len(CLASSES)


def counts(pred: np.ndarray, gt: np.ndarray) -> dict | None:
    """Per-image intersection/union/correct/total counts over valid pixels."""
    valid = gt != IGNORE
    p, g = pred[valid], gt[valid]
    if g.size == 0:
        return None
    inter = [int(((p == c) & (g == c)).sum()) for c in range(_N)]
    union = [int(((p == c) | (g == c)).sum()) for c in range(_N)]
    return {
        "intersection": inter,
        "union": union,
        "correct": int((p == g).sum()),
        "total": int(g.size),
    }


def aggregate(rows: list[dict]) -> dict:
    """Global mIoU + pixel accuracy + per-class IoU from accumulated counts."""
    inter = np.zeros(_N, dtype=np.int64)
    union = np.zeros(_N, dtype=np.int64)
    correct = total = 0
    for r in rows:
        inter += np.asarray(r["intersection"], dtype=np.int64)
        union += np.asarray(r["union"], dtype=np.int64)
        correct += r["correct"]
        total += r["total"]

    per_class = {
        CLASSES[c]: float(inter[c] / union[c])
        for c in range(_N) if union[c] > 0
    }
    miou = float(np.mean(list(per_class.values()))) if per_class else 0.0
    return {
        "miou": miou,
        "pixel_accuracy": correct / max(total, 1),
        "n_classes_with_support": len(per_class),
        "per_class_iou": per_class,
    }


def map_to_supercat(label_map: np.ndarray, trainid_to_supercat: np.ndarray) -> np.ndarray:
    """Map fine train ids (or IGNORE) to super-category ids."""
    out = np.full(label_map.shape, IGNORE, dtype=np.int32)
    valid = (label_map != IGNORE) & (label_map >= 0) & (label_map < len(trainid_to_supercat))
    out[valid] = trainid_to_supercat[label_map[valid]]
    return out


def counts_supercat(pred: np.ndarray, gt: np.ndarray, n_super: int) -> dict | None:
    """Intersection/union counts when pred and gt share super-category label space."""
    valid = gt != IGNORE
    p, g = pred[valid], gt[valid]
    if g.size == 0:
        return None
    inter = [int(((p == c) & (g == c)).sum()) for c in range(n_super)]
    union = [int(((p == c) | (g == c)).sum()) for c in range(n_super)]
    return {
        "intersection": inter,
        "union": union,
        "correct": int((p == g).sum()),
        "total": int(g.size),
    }


def counts_coarse_pass(
    pred_coarse: np.ndarray,
    gt_fine: np.ndarray,
    trainid_to_supercat: np.ndarray,
    n_super: int,
) -> dict | None:
    """Coarse-pass pred (super-cat ids) vs GT mapped to super-categories."""
    gt_c = map_to_supercat(gt_fine, trainid_to_supercat)
    return counts_supercat(pred_coarse, gt_c, n_super)


def counts_coarse_from_fine(
    pred_fine: np.ndarray,
    gt_fine: np.ndarray,
    trainid_to_supercat: np.ndarray,
    n_super: int,
) -> dict | None:
    """Fine pred collapsed to super-categories vs GT mapped to super-categories."""
    pred_c = map_to_supercat(pred_fine, trainid_to_supercat)
    gt_c = map_to_supercat(gt_fine, trainid_to_supercat)
    return counts_supercat(pred_c, gt_c, n_super)


def aggregate_supercat(rows: list[dict], n_super: int, class_names: list[str]) -> dict:
    """Global mIoU + pixel accuracy over n_super super-categories."""
    inter = np.zeros(n_super, dtype=np.int64)
    union = np.zeros(n_super, dtype=np.int64)
    correct = total = 0
    for r in rows:
        inter += np.asarray(r["intersection"], dtype=np.int64)
        union += np.asarray(r["union"], dtype=np.int64)
        correct += r["correct"]
        total += r["total"]

    per_class = {
        class_names[c]: float(inter[c] / union[c])
        for c in range(n_super) if union[c] > 0
    }
    miou = float(np.mean(list(per_class.values()))) if per_class else 0.0
    return {
        "miou": miou,
        "pixel_accuracy": correct / max(total, 1),
        "n_classes_with_support": len(per_class),
        "per_class_iou": per_class,
    }
