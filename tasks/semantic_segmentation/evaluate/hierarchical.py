"""Fuse 7-category coarse map with 19-class fine decode."""

from __future__ import annotations

import numpy as np
from PIL import Image

from palette import IGNORE, PROMPT_COLOURS, TRAINID_TO_SUPERCAT


def fuse_per_cat(
    pred_coarse: np.ndarray,
    fine_by_cat: dict[int, np.ndarray],
) -> np.ndarray:
    """Merge per-super-category fine decodes using coarse regions."""
    out = np.full(pred_coarse.shape, IGNORE, dtype=np.int32)
    for cat, pred_fine in fine_by_cat.items():
        mask = pred_coarse == cat
        if mask.any():
            out[mask] = pred_fine[mask]
    return out


def fuse(
    pred7: np.ndarray,
    gen19: Image.Image,
    hw: tuple[int, int],
    present: list[int],
) -> np.ndarray:
    """Constrain 19-class decode so each pixel stays in the pass-1 super-category."""
    h, w = hw
    rgb = np.asarray(
        gen19.convert("RGB").resize((w, h), Image.NEAREST), dtype=np.float32
    )
    colours = np.array([PROMPT_COLOURS[t][1] for t in present], dtype=np.float32)
    dist = np.linalg.norm(rgb[:, :, None, :] - colours[None, None, :, :], axis=-1)

    out = np.full((h, w), IGNORE, dtype=np.int32)
    slots_by_cat: dict[int, list[int]] = {}
    for slot, tid in enumerate(present):
        slots_by_cat.setdefault(int(TRAINID_TO_SUPERCAT[tid]), []).append(slot)

    for cat, slots in slots_by_cat.items():
        mask7 = pred7 == cat
        if not mask7.any():
            continue
        local_best = np.argmin(dist[:, :, slots], axis=-1)
        assigned = np.array([present[slots[i]] for i in range(len(slots))], dtype=np.int32)
        out[mask7] = assigned[local_best][mask7]
    return out
