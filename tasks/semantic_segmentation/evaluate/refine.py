"""Lightweight label-map post-refinement (milliseconds per Cityscapes frame).

Two cheap ops, both O(H*W) with separable filters:
  1. mode filter  — local majority vote, removes colour-decode speckle
  2. blob removal — drop tiny connected components, fill from neighbours
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from palette import CLASSES, IGNORE


def mode_filter(pred: np.ndarray, window: int = 5) -> np.ndarray:
    """Per-pixel majority class in a square window (uniform-filter vote)."""
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    n = len(CLASSES)
    h, w = pred.shape
    votes = np.zeros((h, w, n), dtype=np.float32)
    for c in range(n):
        votes[:, :, c] = ndi.uniform_filter((pred == c).astype(np.float32), size=window)
    return votes.argmax(axis=-1).astype(np.int32)


def remove_small_blobs(pred: np.ndarray, min_area: int = 100) -> np.ndarray:
    """Remove connected components smaller than min_area; fill with local mode."""
    if min_area <= 0:
        return pred

    out = pred.copy()
    holes = np.zeros(pred.shape, dtype=bool)
    structure = np.ones((3, 3), dtype=np.uint8)

    for c in range(len(CLASSES)):
        labeled, n = ndi.label(pred == c, structure=structure)
        if n == 0:
            continue
        sizes = ndi.sum(np.ones_like(labeled), labeled, index=range(1, n + 1))
        for comp_id, size in enumerate(sizes, start=1):
            if size < min_area:
                mask = labeled == comp_id
                holes |= mask
                out[mask] = IGNORE

    if not holes.any():
        return out

    filled = mode_filter(np.where(holes, 0, out), window=3)
    out[holes] = filled[holes]
    return out


def refine(
    pred: np.ndarray,
    *,
    window: int = 5,
    min_area: int = 100,
    mode: bool = True,
    blobs: bool = True,
) -> np.ndarray:
    """Apply enabled refinement stages in order."""
    out = pred
    if mode:
        out = mode_filter(out, window=window)
    if blobs:
        out = remove_small_blobs(out, min_area=min_area)
    return out
