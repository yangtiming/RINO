"""Panoptic Quality (PQ) — the standard panoptic metric, computed globally.

Both prediction and ground truth are passed as a single ``enc`` map (H, W):

    enc == 0                      void / unlabelled (ignored in scoring)
    enc  > 0                      one distinct segment per unique value,
                                  with  class = enc // 1000 - 1  (train id),
                                  and the low 3 digits a per-image instance idx.

Per image we accumulate, per class, the matched-IoU sum and the TP/FP/FN segment
counts (COCO/panopticapi matching: a predicted segment matches a GT segment of
the same class iff their IoU > 0.5, which makes the match unique). PQ is then
formed once over whole-dataset totals — like the semantic-seg global mIoU — so
rare classes contribute correctly:

    PQ_c = sum_TP IoU / (TP + 0.5*FP + 0.5*FN) = SQ_c * RQ_c
    SQ_c = sum_TP IoU / TP                      (segmentation quality)
    RQ_c = TP / (TP + 0.5*FP + 0.5*FN)          (recognition quality)

Validated against the official panopticapi implementation: on Mask2Former
Cityscapes predictions our PQ/SQ/RQ match panopticapi to ~1e-16
(see ``run_baseline_m2f.py``).
"""

from __future__ import annotations

import numpy as np

from palette import Palette

_DIV = 1000  # enc = (train_id + 1) * _DIV + instance_idx


def _class_of(val: int) -> int:
    return val // _DIV - 1


def pq_counts(pred_enc: np.ndarray, gt_enc: np.ndarray, n_classes: int) -> dict:
    """Per-image, per-class {iou_sum, tp, fp, fn} as four length-``n_classes`` lists.

    Lists (not dicts) so the result round-trips through JSON for shard merging.
    """
    iou_sum = [0.0] * n_classes
    tp = [0] * n_classes
    fp = [0] * n_classes
    fn = [0] * n_classes

    pred_ids, pred_cnt = np.unique(pred_enc, return_counts=True)
    gt_ids, gt_cnt = np.unique(gt_enc, return_counts=True)
    pred_area = dict(zip(pred_ids.tolist(), pred_cnt.tolist()))
    gt_area = dict(zip(gt_ids.tolist(), gt_cnt.tolist()))

    # Pairwise intersections in one pass via id pairing (gt, pred) -> count.
    off = int(pred_enc.max()) + 1
    pair = gt_enc.astype(np.int64) * off + pred_enc.astype(np.int64)
    pair_ids, pair_cnt = np.unique(pair, return_counts=True)
    inter: dict[tuple[int, int], int] = {}
    for pid, c in zip(pair_ids.tolist(), pair_cnt.tolist()):
        inter[(pid // off, pid % off)] = c

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    # --- true positives: same class, IoU > 0.5 (unique by construction) ------
    for (g, p), i in inter.items():
        if g == 0 or p == 0:
            continue
        cg, cp = _class_of(g), _class_of(p)
        if cg != cp:
            continue
        # Match panopticapi: pixels the prediction covers that are VOID in the
        # GT (gt id 0) are not counted against it, so drop them from the union.
        void = inter.get((0, p), 0)
        union = gt_area[g] + pred_area[p] - i - void
        iou = i / union if union > 0 else 0.0
        if iou > 0.5:
            tp[cg] += 1
            iou_sum[cg] += iou
            matched_gt.add(g)
            matched_pred.add(p)

    # --- false negatives: unmatched GT segments ------------------------------
    for g in gt_ids.tolist():
        if g == 0 or g in matched_gt:
            continue
        fn[_class_of(g)] += 1

    # --- false positives: unmatched pred segments, unless mostly on void -----
    for p in pred_ids.tolist():
        if p == 0 or p in matched_pred:
            continue
        void_overlap = inter.get((0, p), 0)
        if pred_area[p] > 0 and void_overlap / pred_area[p] > 0.5:
            continue
        fp[_class_of(p)] += 1

    return {"iou_sum": iou_sum, "tp": tp, "fp": fp, "fn": fn}


def aggregate(rows: list[dict], pal: Palette) -> dict:
    """Global PQ/SQ/RQ (+ things/stuff splits + per-class) from accumulated counts."""
    n = len(pal.classes)
    iou_sum = np.zeros(n)
    tp = np.zeros(n, dtype=np.int64)
    fp = np.zeros(n, dtype=np.int64)
    fn = np.zeros(n, dtype=np.int64)
    for r in rows:
        iou_sum += np.asarray(r["iou_sum"], dtype=np.float64)
        tp += np.asarray(r["tp"], dtype=np.int64)
        fp += np.asarray(r["fp"], dtype=np.int64)
        fn += np.asarray(r["fn"], dtype=np.int64)

    per_class = {}
    for c in range(n):
        support = tp[c] + fp[c] + fn[c]
        if support == 0:
            continue
        denom = tp[c] + 0.5 * fp[c] + 0.5 * fn[c]
        pq = float(iou_sum[c] / denom) if denom > 0 else 0.0
        sq = float(iou_sum[c] / tp[c]) if tp[c] > 0 else 0.0
        rq = float(tp[c] / denom) if denom > 0 else 0.0
        per_class[pal.classes[c]] = {
            "pq": pq, "sq": sq, "rq": rq,
            "tp": int(tp[c]), "fp": int(fp[c]), "fn": int(fn[c]),
        }

    def _mean(train_ids) -> dict:
        keys = [pal.classes[c] for c in train_ids if pal.classes[c] in per_class]
        if not keys:
            return {"pq": 0.0, "sq": 0.0, "rq": 0.0, "n": 0}
        return {
            "pq": float(np.mean([per_class[k]["pq"] for k in keys])),
            "sq": float(np.mean([per_class[k]["sq"] for k in keys])),
            "rq": float(np.mean([per_class[k]["rq"] for k in keys])),
            "n": len(keys),
        }

    overall = _mean(range(n))
    return {
        "pq": overall["pq"],
        "sq": overall["sq"],
        "rq": overall["rq"],
        "pq_things": _mean(sorted(pal.thing_train_ids))["pq"],
        "pq_stuff": _mean(sorted(pal.stuff_train_ids))["pq"],
        "n_classes_with_support": overall["n"],
        "per_class": per_class,
    }
