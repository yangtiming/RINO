"""10-category super-class prompt + decode for ADE20K hierarchical segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from palette import IGNORE, TRAINID_TO_SUPERCAT

N_SUPER = 10

CAT10_GROUP_NAMES = {
    0: "walls, floors, roads, and stairs",
    1: "buildings and large structures",
    2: "sky and water",
    3: "trees, grass, and plants",
    4: "furniture such as chairs, tables, and beds",
    5: "doors, windows, lamps, and signs",
    6: "people and animals",
    7: "cars, buses, and other vehicles",
    8: "appliances and bathroom fixtures",
    9: "small objects and decorations",
}

CAT10_PROMPT_COLOURS = [
    ("red",     (255,   0,   0)),
    ("orange",  (255, 165,   0)),
    ("cyan",    (  0, 255, 255)),
    ("green",   (  0, 255,   0)),
    ("blue",    (  0,   0, 255)),
    ("magenta", (255,   0, 255)),
    ("yellow",  (255, 255,   0)),
    ("purple",  (128,   0, 128)),
    ("teal",    (  0, 128, 128)),
    ("pink",    (255, 192, 203)),
]

_PROMPT_TEMPLATE = (
    "Turn this image into a flat segmentation mask using only solid colors. "
    "Paint {category_color_list}, and everything else solid black. "
    "Each object must be filled completely as one single-color region from edge to edge "
    "— no internal details should be visible. No textures, no gradients."
)


def present_cats(gt_train: np.ndarray) -> list[int]:
    present_train = sorted(set(gt_train.ravel().tolist()) - {IGNORE})
    return sorted({int(TRAINID_TO_SUPERCAT[t]) for t in present_train})


def build_prompt(present_cats: list[int]) -> str:
    parts = [
        f"all {CAT10_GROUP_NAMES[c]} solid {CAT10_PROMPT_COLOURS[c][0]}"
        for c in present_cats
    ]
    return _PROMPT_TEMPLATE.replace("{category_color_list}", ", ".join(parts))


def decode(image: Image.Image, hw: tuple[int, int], present_cats: list[int]) -> np.ndarray:
    h, w = hw
    rgb = np.asarray(
        image.convert("RGB").resize((w, h), Image.NEAREST), dtype=np.float32
    )
    colours = np.array(
        [CAT10_PROMPT_COLOURS[c][1] for c in present_cats] + [(0, 0, 0)],
        dtype=np.float32,
    )
    dist = np.linalg.norm(rgb[:, :, None, :] - colours[None, None, :, :], axis=-1)
    nearest = np.argmin(dist, axis=-1)

    out = np.full((h, w), IGNORE, dtype=np.int32)
    for slot, cat_id in enumerate(present_cats):
        out[nearest == slot] = cat_id
    return out
