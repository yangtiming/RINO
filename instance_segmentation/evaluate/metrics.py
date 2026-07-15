"""SA-Co/Gold pmF1 metric.

For each query (image, NP):
  - pred_masks = list[bool array]   from editor + decoder
  - gt_masks   = list[bool array]   from RLE decode
  - At each IoU threshold in [0.5, 0.55, ..., 0.95], greedy-match preds->gts.
    A negative query (no GTs) contributes only FPs.

Micro-F1 per threshold over the whole evaluation pool, then average:
    pmF1 = mean_{thr} 2*TP / (2*TP + FP + FN)

cgF1 requires an image-level binary "is the NP present?" classifier (IL_MCC)
that the editor doesn't natively give us, so we report pmF1 only.
"""

from __future__ import annotations

import numpy as np

_IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return inter / union


def _greedy(pred_masks, gt_masks, thr: float) -> tuple[int, int, int]:
    """tp, fp, fn for one (image, NP) query at one IoU threshold."""
    matched = [False] * len(gt_masks)
    tp = 0
    for pm in pred_masks:
        best_iou, best_g = 0.0, -1
        for g, gm in enumerate(gt_masks):
            if matched[g]:
                continue
            v = _iou(pm, gm)
            if v > best_iou:
                best_iou, best_g = v, g
        if best_g >= 0 and best_iou >= thr:
            tp += 1
            matched[best_g] = True
    fp = len(pred_masks) - tp
    fn = sum(1 for m in matched if not m)
    return tp, fp, fn


def pmf1(per_query: list[tuple[list, list]]) -> tuple[float, list[float]]:
    """per_query: list of (pred_masks, gt_masks). Returns (mean_f1, per_thr_f1)."""
    per_thr = {float(t): [0, 0, 0] for t in _IOU_THRESHOLDS}
    for pred_masks, gt_masks in per_query:
        for thr in _IOU_THRESHOLDS:
            tp, fp, fn = _greedy(pred_masks, gt_masks, thr)
            per_thr[float(thr)][0] += tp
            per_thr[float(thr)][1] += fp
            per_thr[float(thr)][2] += fn
    f1s = []
    for thr in _IOU_THRESHOLDS:
        tp, fp, fn = per_thr[float(thr)]
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s)), f1s


def il_mcc(pred_present: list[bool], gt_present: list[bool]) -> float:
    """Image-level Matthews correlation coefficient.

    For each query we predict whether the NP is present (any pred mask) vs the
    GT label (positive = has masks). MCC handles class imbalance — SA-Co has
    far more negatives than positives.
        MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    """
    tp = sum(1 for p, g in zip(pred_present, gt_present) if p and g)
    tn = sum(1 for p, g in zip(pred_present, gt_present) if not p and not g)
    fp = sum(1 for p, g in zip(pred_present, gt_present) if p and not g)
    fn = sum(1 for p, g in zip(pred_present, gt_present) if not p and g)
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0:
        return 0.0
    return (tp * tn - fp * fn) / np.sqrt(denom)


def cgf1(pmf1_score: float, ilmcc_score: float) -> float:
    """Combined classification + segmentation: cgF1 = 100 * pmF1 * IL_MCC.

    Per SAM3 SA-Co/Gold definition. IL_MCC ranges in [-1, 1]; negative MCC
    clamped to 0 (a worse-than-chance classifier shouldn't reward the model).
    """
    return 100.0 * pmf1_score * max(ilmcc_score, 0.0)
