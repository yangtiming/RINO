"""Encode/decode surface normals <-> RGB (standard normal-map convention).

A unit normal (x, y, z) in [-1, 1]^3 maps to colour ((x+1)/2, (y+1)/2, (z+1)/2):
    facing camera (0,0,1)  -> light blue
    facing up     (0,1,0)  -> light green
    facing right  (1,0,0)  -> light red
The exact axis/sign convention a given model emits is unknown, so evaluation
calibrates it (see metrics.calibrate); the decoder here is convention-agnostic.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-8


def to_unit(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalise an array of normals to (H,W,3) unit vectors + a validity mask.

    Accepts (H,W,3) or (3,H,W). Validity = original vector had non-trivial
    length (so padded/zero regions are excluded).
    """
    if normals.ndim == 3 and normals.shape[0] == 3:
        normals = np.transpose(normals, (1, 2, 0))
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    unit = normals / np.clip(length, EPS, None)
    return unit, (length[..., 0] > 0.5)


def decode_normals(image: Image.Image) -> np.ndarray:
    """Generated RGB normal map -> (H,W,3) unit normals (raw convention)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    unit, _ = to_unit(rgb * 2.0 - 1.0)
    return unit


def encode_normals(unit: np.ndarray) -> np.ndarray:
    """(H,W,3) unit normals -> uint8 RGB (for visualisation)."""
    return ((unit + 1.0) / 2.0 * 255).clip(0, 255).astype(np.uint8)
