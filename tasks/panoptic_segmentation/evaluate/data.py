"""Panoptic val loaders for Cityscapes / ADE20K-150 / COCO panoptic val2017.

One interface for all three: ``detect(root)`` guesses the dataset from the
directory shape; ``discover(pal, root)`` -> a list of opaque entries;
``load(pal, entry)`` -> ``(PIL image, gt enc map)``. The canonical enc map is
``0`` for void and ``(train_id + 1) * 1000 + instance_idx`` per segment.

Expected directory shapes (see each ``_discover_*``):

    cityscapes:  <root>/leftImg8bit/val/<city>/*_leftImg8bit.png
                 <root>/gtFine/val/<city>/*_gtFine_instanceIds.png
    ade20k:      <root>/ADEChallengeData2016/images/validation/*.jpg
                 <root>/ADEChallengeData2016/annotations/validation/*.png  (semantic)
                 <root>/annotations_instance/validation/*.png              (instance)
    coco:        <root>/val2017/*.jpg
                 <root>/annotations/panoptic_val2017.json (+ panoptic_val2017/*.png)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from palette import INSTANCE_OFFSET, Palette

_ENC_DIV = 1000


def detect(root: str | Path) -> str:
    """Guess the dataset name from the directory shape."""
    root = Path(root)
    if (root / "leftImg8bit").is_dir() or (root / "gtFine").is_dir():
        return "cityscapes"
    if (root / "ADEChallengeData2016").is_dir():
        return "ade20k"
    if (root / "annotations" / "panoptic_val2017.json").is_file():
        return "coco"
    raise FileNotFoundError(f"could not detect a panoptic dataset under {root}")


# --------------------------------------------------------------------------- #
# Cityscapes
# --------------------------------------------------------------------------- #
def _discover_cityscapes(root: Path) -> list[dict]:
    img_root = root / "leftImg8bit" / "val"
    gt_root = root / "gtFine" / "val"
    if not img_root.is_dir():
        raise FileNotFoundError(f"expected {img_root}")
    out = []
    for city in sorted(p for p in img_root.iterdir() if p.is_dir()):
        for img in sorted(city.glob("*_leftImg8bit.png")):
            stem = img.stem.replace("_leftImg8bit", "")
            gt = gt_root / city.name / f"{stem}_gtFine_instanceIds.png"
            if gt.exists():
                out.append({"img": img, "gt": gt})
    return out


def _load_cityscapes(pal: Palette, entry: dict) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(entry["img"]).convert("RGB")
    instance_ids = np.asarray(Image.open(entry["gt"]), dtype=np.int32)
    enc = np.zeros(instance_ids.shape, dtype=np.int32)
    local: dict[int, int] = {}  # train_id -> next instance index
    for v in np.unique(instance_ids):
        v = int(v)
        label_id = v // INSTANCE_OFFSET if v >= INSTANCE_OFFSET else v
        train = int(pal.label_to_train(np.array([label_id]))[0])
        if train == 255:  # not an eval class -> void
            continue
        idx = local.get(train, 0)
        local[train] = idx + 1
        enc[instance_ids == v] = (train + 1) * _ENC_DIV + idx
    return image, enc


# --------------------------------------------------------------------------- #
# ADE20K-150
# --------------------------------------------------------------------------- #
def _discover_ade20k(root: Path) -> list[dict]:
    img_dir = root / "ADEChallengeData2016" / "images" / "validation"
    sem_dir = root / "ADEChallengeData2016" / "annotations" / "validation"
    inst_dir = root / "annotations_instance" / "validation"
    out = []
    for img in sorted(img_dir.glob("*.jpg")):
        stem = img.stem
        out.append({"img": img, "sem": sem_dir / f"{stem}.png",
                    "inst": inst_dir / f"{stem}.png"})
    return out


def _load_ade20k(pal: Palette, entry: dict) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(entry["img"]).convert("RGB")
    sem = np.asarray(Image.open(entry["sem"]))        # (H,W) class 1..150, 0 void
    if sem.ndim == 3:
        sem = sem[..., 0]
    enc = np.zeros(sem.shape, dtype=np.int32)
    counter = [0] * len(pal.classes)

    inst = np.asarray(Image.open(entry["inst"]))
    if inst.ndim == 3:
        key = inst[..., 0].astype(np.int32) * 256 + inst[..., 1].astype(np.int32)
    else:
        key = np.zeros(sem.shape, dtype=np.int32)

    assigned = np.zeros(sem.shape, dtype=bool)
    # things: one segment per instance group, class from semantic majority
    for k in np.unique(key):
        if k == 0:
            continue
        m = key == k
        sv = sem[m]
        sv = sv[sv > 0]
        if sv.size == 0:
            continue
        t = int(np.bincount(sv).argmax()) - 1         # train_id 0..149
        enc[m] = (t + 1) * _ENC_DIV + counter[t]
        counter[t] += 1
        assigned |= m

    # stuff: remaining labelled pixels, one segment per stuff class
    rest = (~assigned) & (sem > 0)
    for s in np.unique(sem[rest]):
        t = int(s) - 1
        if t not in pal.stuff_train_ids:              # thing pixels w/o instance -> void
            continue
        mm = rest & (sem == s)
        enc[mm] = (t + 1) * _ENC_DIV + counter[t]
        counter[t] += 1
    return image, enc


# --------------------------------------------------------------------------- #
# COCO panoptic val2017
# --------------------------------------------------------------------------- #
def _discover_coco(root: Path) -> list[dict]:
    ann = json.loads((root / "annotations" / "panoptic_val2017.json").read_text())
    img_dir = root / "val2017"
    png_dir = root / "annotations" / "panoptic_val2017"
    return [{"img": img_dir / f"{a['image_id']:012d}.jpg",
             "png": png_dir / a["file_name"],
             "segments_info": a["segments_info"]} for a in ann["annotations"]]


def _load_coco(pal: Palette, entry: dict) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(entry["img"]).convert("RGB")
    pan = np.asarray(Image.open(entry["png"]).convert("RGB"), dtype=np.uint32)
    id_map = pan[..., 0] + pan[..., 1] * 256 + pan[..., 2] * 256 * 256
    enc = np.zeros(id_map.shape, dtype=np.int32)
    counter = [0] * len(pal.classes)
    for seg in entry["segments_info"]:
        if seg.get("iscrowd", 0):
            continue  # crowd regions are void
        t = pal.cat_id_to_train.get(seg["category_id"])
        if t is None:
            continue
        m = id_map == seg["id"]
        if not m.any():
            continue
        enc[m] = (t + 1) * INSTANCE_OFFSET + counter[t]
        counter[t] += 1
    return image, enc


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
_DISCOVER = {"cityscapes": _discover_cityscapes, "ade20k": _discover_ade20k,
             "coco": _discover_coco}
_LOAD = {"cityscapes": _load_cityscapes, "ade20k": _load_ade20k,
         "coco": _load_coco}


def discover(pal: Palette, root: str | Path) -> list[dict]:
    return _DISCOVER[pal.name](Path(root))


def load(pal: Palette, entry: dict) -> tuple[Image.Image, np.ndarray]:
    return _LOAD[pal.name](pal, entry)
