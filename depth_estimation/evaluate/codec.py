"""Decode a generated depth visualization into a relative depth map.

Two decode modes (the prompt and the decoder must agree on which the model was
asked to produce):

    luminance  — grayscale image, brightness = distance. Read ITU-R BT.709 luma.
    <colormap> — false-colour image (plasma / inferno / viridis / magma ...).
                 Invert the colormap: nearest of its 256-colour LUT -> scalar.

Only the *ordering* of values matters: evaluation aligns prediction to ground
truth with a per-image affine fit, so absolute scale/offset — and polarity — are
recovered downstream.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

_LUT_CACHE: dict[str, np.ndarray] = {}


def _colormap_lut(name: str) -> np.ndarray:
    """256x3 RGB lookup table for a named matplotlib colormap, in [0, 1]."""
    if name not in _LUT_CACHE:
        import matplotlib

        cmap = matplotlib.colormaps[name]
        _LUT_CACHE[name] = cmap(np.linspace(0, 1, 256))[:, :3]
    return _LUT_CACHE[name]


def decode_depth(image: Image.Image, mode: str = "luminance") -> np.ndarray:
    """Generated RGB image -> (H, W) float relative-depth proxy in [0, 1].

    ``mode='luminance'`` for grayscale prompts; a colormap name (e.g. 'plasma')
    for false-colour prompts.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    if mode == "luminance":
        return rgb @ _LUMA

    lut = _colormap_lut(mode)                       # (256, 3)
    flat = rgb.reshape(-1, 3)                        # (N, 3)
    best_idx = np.zeros(len(flat), dtype=np.int32)
    best_d = np.full(len(flat), np.inf)
    for i, colour in enumerate(lut):                # loop 256 colours: low mem
        d = np.sum((flat - colour) ** 2, axis=1)
        closer = d < best_d
        best_d[closer] = d[closer]
        best_idx[closer] = i
    return (best_idx / 255.0).reshape(rgb.shape[:2])
