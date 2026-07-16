"""Cityscapes 19-class definitions: names, prompt colours, GT id mapping.

The model is asked to paint each requested class a distinct flat colour; we then
assign each output pixel to the nearest requested colour. Two colour roles:
    PROMPT_COLOURS  - what we tell the model to use AND decode against
    VIS_COLOURS     - official Cityscapes palette, for human-readable overlays
"""

from __future__ import annotations

import numpy as np

CLASSES = [
    "road", "sidewalk", "building", "wall", "fence",
    "pole", "traffic light", "traffic sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]
IGNORE = 255

# 19-class train id -> 7 super-category id.
TRAINID_TO_7CAT = np.array(
    [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 5, 6, 6, 6, 6, 6, 6],
    dtype=np.int32,
)
TRAINID_TO_SUPERCAT = TRAINID_TO_7CAT

# Palette version tag — included in output dir when not palv1.
PALETTE_TAG = "palv1"

# (colour name used in the prompt text, RGB used for decoding) per train id.
PROMPT_COLOURS = [
    ("red",         (255,   0,   0)),
    ("yellow",      (255, 255,   0)),
    ("orange",      (255, 165,   0)),
    ("purple",      (128,   0, 128)),
    ("brown",       (139,  69,  19)),
    ("magenta",     (255,   0, 255)),
    ("dark yellow", (200, 200,   0)),
    ("pink",        (255, 192, 203)),
    ("green",       (  0, 255,   0)),
    ("light green", (144, 238, 144)),
    ("cyan",        (  0, 255, 255)),
    ("blue",        (  0,   0, 255)),
    ("dark blue",   (  0,   0, 128)),
    ("white",       (255, 255, 255)),
    ("gray",        (128, 128, 128)),
    ("dark green",  (  0, 128,   0)),
    ("dark red",    (128,   0,   0)),
    ("light blue",  (128, 128, 255)),
    ("light pink",  (255, 182, 193)),
]

VIS_COLOURS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
]

# Cityscapes labelId (0..33) -> trainId (0..18, else IGNORE).
_LABEL_TO_TRAIN = np.full(34, IGNORE, dtype=np.uint8)
for _label_id, _train_id in {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}.items():
    _LABEL_TO_TRAIN[_label_id] = _train_id


def label_to_train(label_ids: np.ndarray) -> np.ndarray:
    """Map a Cityscapes ``*_labelIds.png`` array to train ids (IGNORE elsewhere)."""
    out = np.full(label_ids.shape, IGNORE, dtype=np.int32)
    inside = label_ids < len(_LABEL_TO_TRAIN)
    out[inside] = _LABEL_TO_TRAIN[label_ids[inside]]
    return out
