"""PASCAL VOC 2012 val loader.

    <root>/VOC2012/JPEGImages/<id>.jpg
    <root>/VOC2012/SegmentationClass/<id>.png
    <root>/VOC2012/ImageSets/Segmentation/val.txt

``root`` may be ``.../VOCdevkit`` or ``.../VOCdevkit/VOC2012``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _resolve_root(root: str | Path) -> Path:
    root = Path(root)
    if (root / "VOC2012").is_dir():
        return root / "VOC2012"
    if (root / "JPEGImages").is_dir() and (root / "SegmentationClass").is_dir():
        return root
    raise FileNotFoundError(f"expected VOC2012 layout under {root}")


def discover(root: str | Path) -> list[tuple[Path, Path]]:
    voc = _resolve_root(root)
    split = voc / "ImageSets" / "Segmentation" / "val.txt"
    if not split.is_file():
        raise FileNotFoundError(f"expected {split}")
    ids = [line.strip() for line in split.read_text().splitlines() if line.strip()]
    pairs = []
    for stem in ids:
        img = voc / "JPEGImages" / f"{stem}.jpg"
        gt = voc / "SegmentationClass" / f"{stem}.png"
        if img.is_file() and gt.is_file():
            pairs.append((img, gt))
    return pairs


def load(pair: tuple[Path, Path]) -> tuple[Image.Image, np.ndarray]:
    import palette

    image = Image.open(pair[0]).convert("RGB")
    gt = palette.label_to_train(np.asarray(Image.open(pair[1]), dtype=np.int32))
    return image, gt
