"""Detection + instance segmentation AP for COCO val2017 (80 classes).

Mirror of ``metrics.py`` for the VOC layout, but generalised to N_CLASSES=80
COCO indices, and with crowd annotations handled per the COCO protocol
(crowd GTs match predictions but consume neither TP nor FP slots).

For each (class, IoU threshold) we greedily match preds to GTs in score-desc
order. Predictions matched to crowd GTs are dropped from the AP calculation
(ignored), preventing pile-on penalties on crowded scenes.
"""

from __future__ import annotations

import numpy as np

from palette_coco import COCO_CLASSES, N_CLASSES

_IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)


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


def _iou_mask(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(inter / union)


def _match_one_image(pred_objs, pred_scores, gt_objs, gt_crowd, iou_fn, iou_thresh):
    """Greedy match for one (image, class). Crowd GTs are matched but ignored
    in TP/FP/n_gt accounting."""
    order = np.argsort(-np.asarray(pred_scores)) if pred_scores else np.array([], int)
    matched = [False] * len(gt_objs)
    tp, scores = [], []
    for k in order:
        sc = pred_scores[k]
        best_iou, best_g = 0.0, -1
        for g, go in enumerate(gt_objs):
            if matched[g]:
                continue
            v = iou_fn(pred_objs[k], go)
            if v > best_iou:
                best_iou, best_g = v, g
        if best_g >= 0 and best_iou >= iou_thresh:
            matched[best_g] = True
            if gt_crowd[best_g]:
                continue  # drop: matched to crowd
            tp.append(1)
            scores.append(sc)
        else:
            tp.append(0)
            scores.append(sc)
    n_gt_eff = sum(1 for c in gt_crowd if not c)
    return tp, scores, n_gt_eff


def _voc_all_points_ap(precisions, recalls) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _ap_for_class(per_img_tps, per_img_scores, per_img_n_gt) -> float:
    flat_scores = np.concatenate([np.asarray(s) for s in per_img_scores]) \
        if any(per_img_scores) else np.zeros(0)
    flat_tps = np.concatenate([np.asarray(t) for t in per_img_tps]) \
        if any(per_img_tps) else np.zeros(0)
    n_gt = sum(per_img_n_gt)
    if n_gt == 0 or flat_scores.size == 0:
        return 0.0
    order = np.argsort(-flat_scores)
    tps = flat_tps[order]
    fps = 1 - tps
    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / n_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1)
    return _voc_all_points_ap(precisions, recalls)


def _evaluate_one(samples, *, pred_key, gt_key, iou_fn) -> dict:
    by_class_preds = [[] for _ in range(N_CLASSES)]
    by_class_gts = [[] for _ in range(N_CLASSES)]
    for s in samples:
        per_c_preds = [([], []) for _ in range(N_CLASSES)]
        per_c_gts = [([], []) for _ in range(N_CLASSES)]
        for c, geom, sc in s[pred_key]:
            per_c_preds[c][0].append(geom)
            per_c_preds[c][1].append(sc)
        for c, geom, crowd in s[gt_key]:
            per_c_gts[c][0].append(geom)
            per_c_gts[c][1].append(bool(crowd))
        for c in range(N_CLASSES):
            by_class_preds[c].append(per_c_preds[c])
            by_class_gts[c].append(per_c_gts[c])

    per_class_ap50: dict[str, float] = {}
    per_class_ap: dict[str, float] = {}
    n_with_support = 0
    for c in range(N_CLASSES):
        has_gt = any(len(g[0]) for g in by_class_gts[c])
        if not has_gt:
            continue
        n_with_support += 1
        aps = []
        ap50 = None
        for thr in _IOU_THRESHOLDS:
            tps_per_img, scores_per_img, n_gts_per_img = [], [], []
            for (pgeom, pscores), (gobjs, gcrowd) in zip(by_class_preds[c], by_class_gts[c]):
                tp, sc, n = _match_one_image(pgeom, pscores, gobjs, gcrowd,
                                              iou_fn, thr)
                tps_per_img.append(tp)
                scores_per_img.append(sc)
                n_gts_per_img.append(n)
            ap_thr = _ap_for_class(tps_per_img, scores_per_img, n_gts_per_img)
            aps.append(ap_thr)
            if abs(thr - 0.5) < 1e-6:
                ap50 = ap_thr
        per_class_ap50[COCO_CLASSES[c]] = float(ap50 or 0.0)
        per_class_ap[COCO_CLASSES[c]] = float(np.mean(aps))

    mean_ap50 = float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0
    mean_ap = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0
    return {
        "ap50": mean_ap50,
        "ap": mean_ap,
        "n_classes_with_support": n_with_support,
        "per_class_ap50": per_class_ap50,
        "per_class_ap": per_class_ap,
    }


def evaluate(samples: list[dict]) -> dict:
    """Compute box-AP and mask-AP from ``samples`` entries with:
        pred_boxes : list of (class_idx, bbox, score)
        pred_masks : list of (class_idx, mask, score)
        gt_boxes   : list of (class_idx, bbox, is_crowd)
        gt_masks   : list of (class_idx, mask, is_crowd)
    """
    return {
        "box": _evaluate_one(samples, pred_key="pred_boxes", gt_key="gt_boxes",
                             iou_fn=_iou_box),
        "mask": _evaluate_one(samples, pred_key="pred_masks", gt_key="gt_masks",
                              iou_fn=_iou_mask),
    }
