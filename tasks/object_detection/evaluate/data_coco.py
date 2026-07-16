"""COCO val2017 loader — bbox + instance mask GT.

Expects:
    <root>/images/val2017/<file_name>
    <root>/annotations/annotations/instances_val2017.json   (note doubled
        'annotations' is how the on-disk layout came in this project)

Sample: ``(image_path, image_id, list_of_anns)`` where ``list_of_anns`` is the
raw COCO annotation dicts attached to the image (each has ``category_id``,
``segmentation``, ``bbox``, ``area``, etc.).

Mask decoding uses pycocotools so we transparently handle both polygon and
RLE segmentations. Crowd annotations (``iscrowd=1``) are kept but flagged;
metrics may choose to ignore them.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as cmask

from palette_coco import CAT_ID_TO_IDX


def discover(
    root: str | Path, split: str = "val",
) -> list[tuple[Path, int, int, int, list[dict]]]:
    """Return a list of ``(image_path, image_id, height, width, anns)`` tuples.

    Empty-annotation images are dropped (per-class protocol has nothing to ask
    about them; this matches the VOC seg loader's behaviour).
    """
    root = Path(root)
    ann_path = root / "annotations" / "annotations" / f"instances_{split}2017.json"
    img_dir = root / "images" / f"{split}2017"
    if not ann_path.is_file():
        raise FileNotFoundError(f"expected {ann_path}")
    if not img_dir.is_dir():
        raise FileNotFoundError(f"expected {img_dir}")
    d = json.loads(ann_path.read_text())
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    out: list[tuple[Path, int, int, int, list[dict]]] = []
    for im in d["images"]:
        anns = anns_by_img.get(im["id"], [])
        if not anns:
            continue
        out.append((
            img_dir / im["file_name"],
            int(im["id"]),
            int(im["height"]),
            int(im["width"]),
            anns,
        ))
    return out


def _decode_segmentation(seg, h: int, w: int) -> np.ndarray:
    """Decode polygon list / uncompressed RLE / compressed RLE -> (H,W) bool."""
    if isinstance(seg, list):
        rles = cmask.frPyObjects(seg, h, w)
        rle = cmask.merge(rles)
    elif isinstance(seg, dict):
        if isinstance(seg.get("counts"), list):
            rle = cmask.frPyObjects(seg, h, w)
        else:
            rle = seg
            if isinstance(rle["counts"], str):
                rle = {"counts": rle["counts"].encode("ascii"), "size": rle["size"]}
    else:
        raise ValueError(f"unsupported segmentation type: {type(seg)}")
    return cmask.decode(rle).astype(bool)


def load(
    sample: tuple[Path, int, int, int, list[dict]],
) -> tuple[Image.Image, tuple[int, int],
           list[tuple[int, np.ndarray, tuple[int, int, int, int], bool]]]:
    """Load (PIL RGB image, (H, W), parsed GT instance list).

    GT is list of ``(class_idx, mask, bbox, is_crowd)`` where ``class_idx`` is
    contiguous 0..79, ``mask`` is (H, W) bool, ``bbox`` is ``(x0, y0, x1, y1)``
    integer pixel coords.
    """
    img_path, _img_id, h, w, anns = sample
    image = Image.open(img_path).convert("RGB")
    gt = []
    for a in anns:
        if a["category_id"] not in CAT_ID_TO_IDX:
            continue
        c = CAT_ID_TO_IDX[a["category_id"]]
        m = _decode_segmentation(a["segmentation"], h, w)
        if not m.any():
            continue
        # COCO bbox is [x, y, w, h] in float; convert to (x0,y0,x1,y1) int inclusive.
        x, y, bw, bh = a["bbox"]
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = int(round(x + bw)), int(round(y + bh))
        gt.append((c, m, (x0, y0, x1, y1), bool(a.get("iscrowd", 0))))
    return image, (h, w), gt


def present_classes(
    gt: list[tuple[int, np.ndarray, tuple[int, int, int, int], bool]],
) -> list[int]:
    """Sorted unique non-crowd class indices."""
    return sorted({c for c, _, _, d in gt if not d}) or sorted({c for c, _, _, _ in gt})
