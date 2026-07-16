"""ADE20K semantic segmentation (150 classes)."""

from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np

N_CLASSES = 150
IGNORE = 255
PALETTE_TAG = "ade150"

_MODIFIERS = [
    "", "light", "dark", "bright", "deep", "pale", "vivid", "muted", "soft", "rich",
]
_BASE_COLOR_NAMES = [
    "red", "orange", "yellow", "green", "lime", "cyan", "blue", "purple", "pink",
    "brown", "gray", "olive", "teal", "navy", "maroon", "coral", "gold", "violet",
    "salmon", "turquoise",
]

CLASSES: list[str] = [f"class_{i}" for i in range(N_CLASSES)]
PROMPT_COLOURS: list[tuple[str, tuple[int, int, int]]] = []
VIS_COLOURS: list[tuple[int, int, int]] = []
# 150 train ids -> 10 super-categories for hierarchical segmentation.
_CAT_MAP: dict[int, int] = {i: 9 for i in range(N_CLASSES)}
for _i in (0, 3, 5, 6, 11, 13, 32, 42, 52, 53, 54, 59, 61, 91, 95, 96, 121, 140):
    _CAT_MAP[_i] = 0
for _i in (1, 25, 48, 51, 79, 84, 88, 101, 114):
    _CAT_MAP[_i] = 1
for _i in (2, 21, 26, 60, 104, 109, 113, 128):
    _CAT_MAP[_i] = 2
for _i in (4, 9, 16, 17, 29, 34, 46, 66, 68, 72, 94):
    _CAT_MAP[_i] = 3
for _i in (7, 10, 15, 19, 23, 24, 28, 30, 31, 33, 35, 39, 44, 45, 56, 57, 62, 64, 69, 70, 73, 75, 77, 97, 99, 110, 117):
    _CAT_MAP[_i] = 4
for _i in (8, 14, 18, 27, 36, 38, 43, 49, 58, 63, 82, 85, 86, 87, 93, 106, 134, 136):
    _CAT_MAP[_i] = 5
for _i in (12, 92, 126):
    _CAT_MAP[_i] = 6
for _i in (20, 76, 80, 83, 90, 102, 103, 105, 116, 127):
    _CAT_MAP[_i] = 7
for _i in (37, 47, 50, 65, 71, 107, 118, 124, 129, 133, 145, 146):
    _CAT_MAP[_i] = 8

N_SUPER = 10
TRAINID_TO_10CAT = np.array([_CAT_MAP[i] for i in range(N_CLASSES)], dtype=np.int32)
TRAINID_TO_7CAT = TRAINID_TO_10CAT
TRAINID_TO_SUPERCAT = TRAINID_TO_10CAT
_initialized = False


def _build_palette(n: int) -> list[tuple[str, tuple[int, int, int]]]:
    palette: list[tuple[str, tuple[int, int, int]]] = []
    used: set[tuple[int, int, int]] = set()
    while len(palette) < n:
        hue = (len(palette) * 0.618033988749895) % 1.0
        sat = 0.45 + 0.45 * ((len(palette) * 7) % 11) / 10
        val = 0.40 + 0.50 * ((len(palette) * 13) % 11) / 10
        r, g, b = [int(x * 255) for x in colorsys.hsv_to_rgb(hue, sat, val)]
        rgb = (r, g, b)
        if rgb in used:
            continue
        used.add(rgb)
        mod = _MODIFIERS[(len(palette) // len(_BASE_COLOR_NAMES)) % len(_MODIFIERS)]
        base = _BASE_COLOR_NAMES[len(palette) % len(_BASE_COLOR_NAMES)]
        name = base if not mod else f"{mod} {base}"
        palette.append((name, rgb))
    return palette


def _resolve_root(data_dir: Path) -> Path:
    if (data_dir / "ADEChallengeData2016").is_dir():
        return data_dir / "ADEChallengeData2016"
    return data_dir


def _load_class_names(root: Path) -> list[str]:
    info_path = root / "objectInfo150.txt"
    if not info_path.is_file():
        raise FileNotFoundError(f"Class info not found: {info_path}")
    names = [f"class_{i}" for i in range(N_CLASSES)]
    for line in info_path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        idx = int(parts[0]) - 1
        if 0 <= idx < N_CLASSES:
            names[idx] = parts[4].split(",")[0].strip()
    return names


def init(data_root: str | Path) -> None:
    """Load class names from objectInfo150.txt and build colour palette."""
    global PROMPT_COLOURS, VIS_COLOURS, _initialized
    root = _resolve_root(Path(data_root))
    names = _load_class_names(root)
    CLASSES[:] = names
    PROMPT_COLOURS = _build_palette(len(CLASSES))
    VIS_COLOURS = [rgb for _, rgb in PROMPT_COLOURS]
    _initialized = True


def label_to_train(label_ids: np.ndarray) -> np.ndarray:
    """ADE20K annotation: 0=ignore, 1..150=class -> 0..149 / IGNORE."""
    out = np.full(label_ids.shape, IGNORE, dtype=np.int32)
    valid = (label_ids >= 1) & (label_ids <= N_CLASSES)
    out[valid] = label_ids[valid].astype(np.int32) - 1
    return out


# Default palette before init() so imports succeed.
PROMPT_COLOURS = _build_palette(N_CLASSES)
VIS_COLOURS = [rgb for _, rgb in PROMPT_COLOURS]
