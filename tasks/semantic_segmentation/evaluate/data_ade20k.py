"""ADE20K val loader.

    <root>/ADEChallengeData2016/images/validation/*.jpg
    <root>/ADEChallengeData2016/annotations/validation/*.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import palette_ade20k as pal


def _resolve_root(root: str | Path) -> Path:
    root = Path(root)
    if (root / "ADEChallengeData2016").is_dir():
        return root / "ADEChallengeData2016"
    if (root / "images" / "validation").is_dir():
        return root
    raise FileNotFoundError(f"expected ADE20K layout under {root}")


def discover(root: str | Path) -> list[tuple[Path, Path]]:
    ade = _resolve_root(root)
    pal.init(root)
    img_root = ade / "images" / "validation"
    ann_root = ade / "annotations" / "validation"
    if not img_root.is_dir():
        raise FileNotFoundError(f"expected {img_root}")
    if not ann_root.is_dir():
        raise FileNotFoundError(f"expected {ann_root}")
    pairs = []
    for img in sorted(img_root.glob("*.jpg")):
        ann = ann_root / f"{img.stem}.png"
        if ann.exists():
            pairs.append((img, ann))
    return pairs


def load(pair: tuple[Path, Path]) -> tuple[Image.Image, np.ndarray]:
    import palette

    image = Image.open(pair[0]).convert("RGB")
    gt = palette.label_to_train(np.asarray(Image.open(pair[1]), dtype=np.int32))
    return image, gt
