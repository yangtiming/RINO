"""7-category super-class prompt + decode for hierarchical segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from palette import IGNORE, TRAINID_TO_7CAT

CAT7_NAMES = ["flat", "construction", "object", "nature", "sky", "human", "vehicle"]

CAT7_GROUP_NAMES = {
    0: "roads and sidewalks",
    1: "buildings, walls, and fences",
    2: "poles and traffic signs",
    3: "trees and grass",
    4: "sky",
    5: "people",
    6: "vehicles",
}

# (prompt colour name, RGB for decode) per 7-cat id.
CAT7_PROMPT_COLOURS = [
    ("red",     (255,   0,   0)),  # flat
    ("orange",  (255, 165,   0)),  # construction
    ("magenta", (255,   0, 255)),  # object
    ("green",   (  0, 255,   0)),  # nature
    ("cyan",    (  0, 255, 255)),  # sky
    ("blue",    (  0,   0, 255)),  # human
    ("yellow",  (255, 255,   0)),  # vehicle
]

_PROMPT_TEMPLATE = (
    "Turn this image into a flat segmentation mask using only solid colors. "
    "Paint {category_color_list}, and everything else solid black. "
    "Each object must be filled completely as one single-color region from edge to edge "
    "— no internal details should be visible. No textures, no gradients."
)


def present_cats(gt_train: np.ndarray) -> list[int]:
    """7-cat ids present in GT (oracle), sorted."""
    present_train = sorted(set(gt_train.ravel().tolist()) - {IGNORE})
    return sorted({int(TRAINID_TO_7CAT[t]) for t in present_train})


def build_prompt(present_cats: list[int]) -> str:
    parts = [
        f"all {CAT7_GROUP_NAMES[c]} solid {CAT7_PROMPT_COLOURS[c][0]}"
        for c in present_cats
    ]
    return _PROMPT_TEMPLATE.replace("{category_color_list}", ", ".join(parts))


def decode(image: Image.Image, hw: tuple[int, int], present_cats: list[int]) -> np.ndarray:
    """Nearest-colour decode -> (H,W) 7-cat id map (IGNORE for background)."""
    h, w = hw
    rgb = np.asarray(
        image.convert("RGB").resize((w, h), Image.NEAREST), dtype=np.float32
    )
    colours = np.array(
        [CAT7_PROMPT_COLOURS[c][1] for c in present_cats] + [(0, 0, 0)],
        dtype=np.float32,
    )
    dist = np.linalg.norm(rgb[:, :, None, :] - colours[None, None, :, :], axis=-1)
    nearest = np.argmin(dist, axis=-1)

    out = np.full((h, w), IGNORE, dtype=np.int32)
    for slot, cat_id in enumerate(present_cats):
        out[nearest == slot] = cat_id
    return out
