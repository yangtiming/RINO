"""Cityscapes val loader.

    <root>/leftImg8bit/val/<city>/<stem>_leftImg8bit.png
    <root>/gtFine/val/<city>/<stem>_gtFine_labelIds.png

Sample: ``(image_path, gt_labelIds_path)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from palette import label_to_train


def discover(root: str | Path) -> list[tuple[Path, Path]]:
    root = Path(root)
    img_root = root / "leftImg8bit" / "val"
    gt_root = root / "gtFine" / "val"
    if not img_root.is_dir():
        raise FileNotFoundError(f"expected {img_root}")
    pairs = []
    for city in sorted(p for p in img_root.iterdir() if p.is_dir()):
        for img in sorted(city.glob("*_leftImg8bit.png")):
            stem = img.stem.replace("_leftImg8bit", "")
            gt = gt_root / city.name / f"{stem}_gtFine_labelIds.png"
            if gt.exists():
                pairs.append((img, gt))
    return pairs


def load(pair: tuple[Path, Path]) -> tuple[Image.Image, np.ndarray]:
    """Load (RGB image, GT train-id map (H,W))."""
    image = Image.open(pair[0]).convert("RGB")
    gt = label_to_train(np.asarray(Image.open(pair[1]), dtype=np.int32))
    return image, gt
