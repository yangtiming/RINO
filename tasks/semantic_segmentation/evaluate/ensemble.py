"""Per-pixel majority vote across multiple decoded label maps."""

from __future__ import annotations

import numpy as np
from scipy.stats import mode


def majority_vote(maps: list[np.ndarray]) -> np.ndarray:
    """Return the most frequent train-id at each pixel (ties -> lowest id)."""
    if not maps:
        raise ValueError("maps must not be empty")
    if len(maps) == 1:
        return maps[0].copy()
    stack = np.stack(maps, axis=0)
    voted, _ = mode(stack, axis=0, keepdims=False)
    return voted.astype(np.int32)
