"""Monocular depth metrics for zero-shot prediction.

A zero-shot editor outputs *relative* depth with unknown scale/offset, so the
fair comparison aligns the prediction to GT before scoring. We report three
alignment modes; ``affine`` is the headline metric for this project:

    raw     — no alignment (only meaningful for true metric predictors)
    scale   — single median scale (the classic "scale-invariant" protocol)
    affine  — least-squares ``a * pred + b`` (handles unknown scale AND offset,
              and recovers polarity via a negative ``a``)
"""

from __future__ import annotations

import os
import sys

import numpy as np

EPS = 1e-8

# --- official metric code (copied verbatim under ./official, see PROVENANCE.md) --
_OFFDIR = os.path.join(os.path.dirname(__file__), "official")
if _OFFDIR not in sys.path:
    sys.path.insert(0, _OFFDIR)
import torch  # noqa: E402
from marigold_alignment import (  # noqa: E402
    align_depth_least_square,
    depth2disparity,
    disparity2depth,
)
import marigold_metric as _MM  # noqa: E402


def compute_official(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    crop: np.ndarray | None = None,
    min_depth: float = 1e-3,
    max_depth: float = 10.0,
) -> dict[str, float]:
    """Standard zero-shot affine-invariant scoring, built ONLY from copied
    official code (Marigold alignment+metrics, MiDaS-style least squares).

    Qwen luminance / DA disparity are disparity-like, so we align in DISPARITY
    space (the MiDaS / Depth-Anything convention), then score in depth:

        gt_disp = depth2disparity(gt)
        aligned = align_depth_least_square(gt_disp, pred, mask)   # least squares
        pred_depth = disparity2depth(aligned)
        delta1_acc / abs_relative_difference / rmse_linear (Marigold)

    ``crop`` is the dataset-standard evaluation crop (Eigen for NYU, Garg for
    KITTI; None/all-True for DIODE which uses its own mask).
    """
    valid = _valid(pred, gt, mask, min_depth, max_depth)
    if crop is not None:
        valid &= crop
    if valid.sum() < 10:
        return {}

    gt64 = gt.astype(np.float64)
    gt_disp = depth2disparity(gt64)
    aligned_disp, scale, shift = align_depth_least_square(
        gt_disp, pred.astype(np.float64), valid, return_scale_shift=True)
    aligned_disp = np.clip(aligned_disp, 1e-6, None)
    pred_depth = np.clip(disparity2depth(aligned_disp), min_depth, max_depth)

    pt = torch.from_numpy(pred_depth)[None]
    gtt = torch.from_numpy(gt64)[None]
    vm = torch.from_numpy(valid)[None]
    return {
        "delta1": float(_MM.delta1_acc(pt, gtt, vm)),
        "delta2": float(_MM.delta2_acc(pt, gtt, vm)),
        "delta3": float(_MM.delta3_acc(pt, gtt, vm)),
        "abs_rel": float(_MM.abs_relative_difference(pt, gtt, vm)),
        "sq_rel": float(_MM.squared_relative_difference(pt, gtt, vm)),
        "rmse": float(_MM.rmse_linear(pt, gtt, vm)),
        "rmse_log": float(_MM.rmse_log(pt, gtt, vm)),
        "scale": float(scale),
        "shift": float(shift),
    }


def _valid(pred, gt, mask, min_depth, max_depth):
    v = (gt > min_depth) & (gt < max_depth) & np.isfinite(pred)
    if mask is not None:
        v &= mask
    return v


def _core(pred, gt, valid):
    """Standard δ / error metrics on already-aligned, positive predictions."""
    p = np.clip(pred[valid], EPS, None)
    g = gt[valid]
    ratio = np.maximum(p / g, g / p)
    log_diff = np.log(p) - np.log(g)
    return {
        "delta1": float((ratio < 1.25).mean()),
        "delta2": float((ratio < 1.25 ** 2).mean()),
        "delta3": float((ratio < 1.25 ** 3).mean()),
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "sq_rel": float(np.mean((p - g) ** 2 / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "rmse_log": float(np.sqrt(np.mean(log_diff ** 2))),
    }


def compute(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    mode: str = "affine",
    min_depth: float = 1e-3,
    max_depth: float = 10.0,
) -> dict[str, float]:
    """Align ``pred`` to ``gt`` (per ``mode``) and return metrics.

    Returns ``{}`` when there are too few valid pixels to score.
    """
    valid = _valid(pred, gt, mask, min_depth, max_depth)
    if valid.sum() < 10:
        return {}

    p = pred[valid].astype(np.float64)
    g = gt[valid].astype(np.float64)

    if mode == "raw":
        aligned = pred
        extra = {}
    elif mode == "scale":
        med = np.median(p)
        scale = float(np.median(g) / med) if med > EPS else 1.0
        aligned = pred * scale
        extra = {"scale": scale}
    elif mode == "affine":
        # Least squares: [p, 1] @ [a, b]^T ≈ g
        a, b = np.linalg.lstsq(np.stack([p, np.ones_like(p)], -1), g, rcond=None)[0]
        aligned = pred * a + b
        extra = {"affine_a": float(a), "affine_b": float(b)}
    else:
        raise ValueError(f"unknown alignment mode {mode!r}")

    aligned = np.clip(aligned, min_depth, max_depth)
    out = _core(aligned, gt, valid)
    out.update(extra)
    return out


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each key across per-image metric dicts."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
