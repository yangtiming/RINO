"""COCO keypoint dataset loader (top-down, per-person crops).

Layout (standard COCO):
    $DATA_ROOT/val2017/*.jpg
    $DATA_ROOT/annotations/person_keypoints_val2017.json

Each *sample* is one person instance: the image is cropped to the person's bbox
(expanded by a margin) so the editor sees a single person and we sidestep
multi-person association. The tight bbox (w,h) is kept for PCK normalisation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

MARGIN = 0.25          # expand bbox by 25% per side before cropping
MIN_KPTS = 8           # need enough visible joints to score meaningfully
MIN_AREA = 64 * 64     # skip tiny people (undecodable)


def discover(root: str | Path) -> list[dict]:
    root = Path(root)
    img_dir = root / "val2017"
    ann_file = root / "annotations" / "person_keypoints_val2017.json"
    if not img_dir.is_dir() or not ann_file.exists():
        raise FileNotFoundError(f"expected {img_dir} and {ann_file} (COCO layout)")
    coco = json.loads(ann_file.read_text())
    id2name = {im["id"]: im["file_name"] for im in coco["images"]}

    samples = []
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        if ann.get("num_keypoints", 0) < MIN_KPTS or ann.get("area", 0) < MIN_AREA:
            continue
        x, y, w, h = ann["bbox"]
        kpts = np.asarray(ann["keypoints"], dtype=np.float32).reshape(-1, 3)
        samples.append({
            "image": img_dir / id2name[ann["image_id"]],
            "id": f"{ann['image_id']}_{ann['id']}",
            "_bbox_orig": (float(x), float(y), float(w), float(h)),
            "_kpts_orig": kpts,
        })
    samples.sort(key=lambda s: s["id"])     # deterministic for sharding
    return samples


def load(sample: dict):
    """Crop to the (expanded) person bbox.
    Returns (crop, kpts_in_crop, (bbox_w, bbox_h), (x0, y0, x1, y1))."""
    img = Image.open(sample["image"]).convert("RGB")
    W, H = img.size
    x, y, w, h = sample["_bbox_orig"]
    mx, my = w * MARGIN, h * MARGIN
    x0 = max(0, int(round(x - mx)))
    y0 = max(0, int(round(y - my)))
    x1 = min(W, int(round(x + w + mx)))
    y1 = min(H, int(round(y + h + my)))
    crop = img.crop((x0, y0, x1, y1))

    kpts = sample["_kpts_orig"].copy()
    vis = kpts[:, 2] > 0
    kpts[vis, 0] -= x0
    kpts[vis, 1] -= y0
    return crop, kpts, (float(w), float(h)), (x0, y0, x1, y1)
