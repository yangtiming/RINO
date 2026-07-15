"""2D human-pose metrics: PCK (bbox-normalised) + OKS, raw and PA-aligned.

We report two protocols, because a generative editor predicts a pose only up to
an unknown similarity transform (it does not know the crop's absolute pixel
scale/offset):

  * **raw PCK** — absolute image coordinates, the protocol dedicated 2D pose
    detectors (HRNet/ViTPose, COCO OKS-AP) and SAM 3D Body's 2D PCK use. This is
    the directly-comparable number.
  * **PA PCK** — after a per-image robust similarity (scale+translation) fit to
    the GT, isolating pose *structure* from absolute placement (the 2D analogue
    of depth's scale+shift and the PA-MPJPE family in 3D mesh recovery).

PCK is micro-averaged (correct/visible joint counts pooled across all samples).
Only GT keypoints with visibility > 0 are scored; a joint the decoder did not
find (confidence 0) counts as a miss.
"""

from __future__ import annotations

import numpy as np

# COCO per-keypoint OKS sigmas (k = 2*sigma).
OKS_SIGMAS = np.array([
    .26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62,
    1.07, 1.07, .87, .87, .89, .89,
]) / 10.0

PCK_THRESHOLDS = (0.05, 0.1, 0.2)


def _bbox_ref(bbox: tuple[float, float]) -> float:
    """PCK normalisation length = longer bbox side."""
    return float(max(bbox[0], bbox[1]))


def _fit_scale_trans(P, G):
    """Least-squares scale + translation P->G (no rotation)."""
    muP, muG = P.mean(0), G.mean(0)
    s = np.sqrt(((G - muG) ** 2).sum() / (((P - muP) ** 2).sum() + 1e-12))
    return s, muG - s * muP


def align_similarity(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Robust scale+translation fit pred->gt on matched visible joints.
    Mislabelled joints (L/R swaps, stray peaks) are rejected by a residual cut
    so they don't corrupt the global scale."""
    m = (pred[:, 2] > 0) & (gt[:, 2] > 0)
    if m.sum() < 3:
        return pred.copy()
    P, G = pred[m, :2], gt[m, :2]
    s, t = _fit_scale_trans(P, G)
    for _ in range(2):
        res = np.linalg.norm(s * P + t - G, axis=1)
        keep = res <= max(2.0 * np.median(res), 1e-6)
        if keep.sum() < 3 or keep.all():
            break
        s, t = _fit_scale_trans(P[keep], G[keep])
    out = pred.copy()
    f = pred[:, 2] > 0
    out[f, :2] = s * pred[f, :2] + t
    return out


def metrics(pred: np.ndarray, gt: np.ndarray,
            bbox: tuple[float, float]) -> dict[str, float]:
    """Per-sample pooled counts + OKS for raw (c) and PA-aligned (p) predictions."""
    vis = gt[:, 2] > 0
    n_vis = int(vis.sum())
    if n_vis == 0:
        return {}
    ref = _bbox_ref(bbox)
    area = max(bbox[0] * bbox[1], 1.0)
    row: dict[str, float] = {"n_vis": float(n_vis)}
    for tag, p in (("c", pred), ("p", align_similarity(pred, gt))):
        found = p[:, 2] > 0
        d = np.linalg.norm(p[:, :2] - gt[:, :2], axis=1)
        d[~found] = np.inf
        for thr in PCK_THRESHOLDS:
            row[f"{tag}{int(thr * 100):02d}"] = float((d[vis] <= thr * ref).sum())
        if tag == "p":
            e = d[vis] ** 2 / (2 * area * (OKS_SIGMAS[vis] ** 2) + 1e-12)
            row["oks"] = float(np.exp(-e).mean())
    return row


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    nvis = sum(r["n_vis"] for r in rows)
    out: dict[str, float] = {"n_samples": float(len(rows)),
                             "n_keypoints": float(nvis)}
    for thr in PCK_THRESHOLDS:
        ti = int(thr * 100)
        out[f"pck@{thr}"] = float(sum(r[f"c{ti:02d}"] for r in rows) / max(nvis, 1))
        out[f"pa_pck@{thr}"] = float(sum(r[f"p{ti:02d}"] for r in rows) / max(nvis, 1))
    oks = np.array([r["oks"] for r in rows])
    out["oks_mean"] = float(oks.mean())
    thrs = np.arange(0.5, 1.0, 0.05)
    out["oks_ap"] = float(np.mean([(oks >= t).mean() for t in thrs]))
    return out
