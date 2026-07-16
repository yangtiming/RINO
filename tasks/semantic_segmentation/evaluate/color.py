"""sRGB <-> CIELAB helpers for perceptual colour matching."""

from __future__ import annotations

import numpy as np

_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_LAB_EPS = 216 / 24389
_LAB_K = 24389 / 27


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB uint8/float (0..255) to CIELAB. Input shape (..., 3)."""
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _RGB_TO_XYZ.T
    xyz = xyz / _D65
    f = np.where(xyz > _LAB_EPS, np.cbrt(xyz), (_LAB_K * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)
