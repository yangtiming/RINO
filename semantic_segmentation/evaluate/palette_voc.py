"""PASCAL VOC 2012 semantic segmentation (21 classes: background + 20 objects)."""

from __future__ import annotations

import numpy as np

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
IGNORE = 255
PALETTE_TAG = "voc21"

# Prompt colour names + decode RGB (aligned with official VOC visualization colours).
PROMPT_COLOURS = [
    ("black",        (  0,   0,   0)),
    ("dark red",     (128,   0,   0)),
    ("green",        (  0, 128,   0)),
    ("olive",        (128, 128,   0)),
    ("navy",         (  0,   0, 128)),
    ("purple",       (128,   0, 128)),
    ("teal",         (  0, 128, 128)),
    ("gray",         (128, 128, 128)),
    ("maroon",       ( 64,   0,   0)),
    ("red",          (192,   0,   0)),
    ("lime",         ( 64, 128,   0)),
    ("orange",       (192, 128,   0)),
    ("violet",       ( 64,   0, 128)),
    ("magenta",      (192,   0, 128)),
    ("cyan",         ( 64, 128, 128)),
    ("pink",         (192, 128, 128)),
    ("dark green",   (  0,  64,   0)),
    ("brown",        (128,  64,   0)),
    ("bright green", (  0, 192,   0)),
    ("yellow",       (128, 192,   0)),
    ("blue",         (  0,  64, 128)),
]

VIS_COLOURS = [rgb for _, rgb in PROMPT_COLOURS]

# Unused for VOC; kept for API compatibility with hierarchical codec.
TRAINID_TO_7CAT = np.zeros(len(CLASSES), dtype=np.int32)


def label_to_train(label_ids: np.ndarray) -> np.ndarray:
    """VOC SegmentationClass PNG: 0..20 = class, 255 = void."""
    out = label_ids.astype(np.int32, copy=False)
    out = out.copy()
    out[(out < 0) | (out > 20)] = IGNORE
    return out
