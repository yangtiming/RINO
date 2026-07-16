"""RefCOCOg UMD-split loader (canonical refer-toolkit splits).

Annotations come from the jxu124/refcocog HuggingFace parquet which is a 1:1
re-serialization of the original ``refs(umd).p`` + ``instances.json`` produced
by github.com/lichengunc/refer. Row counts match the canonical UMD splits
exactly:

    val   :  2,573 refs / 4,896 expressions
    test  :  5,023 refs
    train : 42,226 refs

Expected on-disk layout::

    <ann_root>/data/validation-*.parquet         # --data
    <ann_root>/data/test-*.parquet
    <ann_root>/data/train-*.parquet

    <images_dir>/COCO_train2014_<id:012d>.jpg    # --images-dir

The ``split`` column inside each parquet file is what selects val/test/train —
the filename prefix is just a hint (a single ``validation-*.parquet`` actually
contains only ``val`` rows).

Schema highlights (jxu124):
    bbox          : list[float], **already xyxy** (top-level column)
    captions      : list[str], one entry per referring expression
    raw_anns      : json string with segmentation polygon list + iscrowd
    raw_image_info: json string with canonical ``file_name``
    image_path    : 'coco/train2014/COCO_train2014_<id:012d>.jpg'

Following the standard REC/RES protocol, we flatten to one sample per
referring expression (each row contributes ``len(captions)`` samples).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

log = logging.getLogger(__name__)

#: parquet filename prefix per split.
_SPLIT_PREFIX = {
    "val": "validation",
    "validation": "validation",
    "test": "test",
    "train": "train",
}


def _shard_paths(root: Path, split: str) -> list[Path]:
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"expected {data_dir}/")
    prefix = _SPLIT_PREFIX.get(split)
    if prefix is None:
        raise ValueError(f"unknown split {split!r}; expected val/test/train")
    paths = sorted(data_dir.glob(f"{prefix}-*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"no parquet shards matching {prefix}-*.parquet under {data_dir}"
        )
    return paths


def discover(
    root: str | Path,
    *,
    split: str = "val",
    images_dir: str | Path,
    expressions: str = "all",
    drop_crowd: bool = True,
) -> list[dict]:
    """Read annotation parquet(s) and emit one dict per referring expression.

    Each returned entry::

        {
            "ref_id":       int,
            "ann_id":       int,
            "image_id":     int,
            "expr_idx":     int,                       # index into captions
            "expression":   str,
            "image_path":   Path,                      # absolute COCO 2014 path
            "bbox_xyxy":    (int, int, int, int),
            "segmentation": list[list[float]],         # COCO polygon list
            "iscrowd":      int,
        }

    ``expressions='all'`` flattens every expression as its own sample
    (matches the standard REC protocol, 4,896 samples on UMD val).
    ``expressions='first'`` keeps only the first expression per ref
    (2,573 samples).
    """
    root = Path(root)
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    paths = _shard_paths(root, split)
    log.info("refcocog discover: %d shard(s) for split=%s under %s",
             len(paths), split, root)

    want_split = "val" if split == "validation" else split
    samples: list[dict] = []
    n_rows = n_crowd_skip = n_missing_img = n_other_split = 0
    for p in paths:
        table = pq.read_table(p, columns=[
            "ref_id", "ann_id", "image_id", "split",
            "captions", "bbox", "raw_anns", "raw_image_info",
        ])
        cols = {name: table.column(name).to_pylist() for name in table.column_names}
        for i in range(table.num_rows):
            if cols["split"][i] != want_split:
                n_other_split += 1
                continue
            n_rows += 1
            ann = json.loads(cols["raw_anns"][i])
            if drop_crowd and int(ann.get("iscrowd", 0)):
                n_crowd_skip += 1
                continue
            img_info = json.loads(cols["raw_image_info"][i])
            img_fname = img_info["file_name"]   # canonical COCO 2014 name
            img_path = images_dir / img_fname
            if not img_path.is_file():
                n_missing_img += 1
                continue
            caps = cols["captions"][i] or []
            if not caps:
                continue
            if expressions == "first":
                caps = caps[:1]
            elif expressions != "all":
                raise ValueError(f"unknown expressions mode: {expressions!r}")
            seg = ann.get("segmentation", [])
            if not isinstance(seg, list):
                # Compressed RLE — fall back to bbox-derived mask in load()
                seg = []
            # Top-level bbox column is **xyxy**, not COCO xywh
            bx0, by0, bx1, by1 = cols["bbox"][i]
            bbox_xyxy = (int(round(bx0)), int(round(by0)),
                         int(round(bx1)), int(round(by1)))
            for k, expr in enumerate(caps):
                samples.append({
                    "ref_id": int(cols["ref_id"][i]),
                    "ann_id": int(cols["ann_id"][i]),
                    "image_id": int(cols["image_id"][i]),
                    "expr_idx": k,
                    "expression": expr.strip(),
                    "image_path": img_path,
                    "bbox_xyxy": bbox_xyxy,
                    "segmentation": seg,
                    "iscrowd": int(ann.get("iscrowd", 0)),
                })
    log.info(
        "refcocog discover: %d rows -> %d expressions (skipped %d crowd, %d missing image, %d other-split, mode=%s)",
        n_rows, len(samples), n_crowd_skip, n_missing_img, n_other_split, expressions,
    )
    return samples


def _polys_to_mask(polys: list[list[float]], h: int, w: int) -> np.ndarray:
    """Rasterize a list of polygons (COCO format) into a boolean mask."""
    from PIL import ImageDraw

    canvas = Image.new("L", (w, h), 0)
    drw = ImageDraw.Draw(canvas)
    for poly in polys:
        if len(poly) < 6:
            continue
        xy = [(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)]
        drw.polygon(xy, outline=1, fill=1)
    return np.asarray(canvas, dtype=bool)


def load(sample: dict) -> tuple[
    Image.Image, tuple[int, int],
    np.ndarray, tuple[int, int, int, int], str,
]:
    """Open image + rasterize GT mask/bbox at native resolution.

    Returns ``(PIL RGB, (H, W), gt_mask, gt_bbox_xyxy, expression)``.
    """
    image = Image.open(sample["image_path"]).convert("RGB")
    w, h = image.size
    bbox = sample["bbox_xyxy"]
    # Clamp to image bounds (raw bbox can spill slightly past edge in COCO).
    x0 = max(0, min(w - 1, bbox[0]))
    y0 = max(0, min(h - 1, bbox[1]))
    x1 = max(x0, min(w - 1, bbox[2]))
    y1 = max(y0, min(h - 1, bbox[3]))
    bbox = (x0, y0, x1, y1)
    seg = sample["segmentation"]
    if seg:
        mask = _polys_to_mask(seg, h, w)
    else:
        mask = np.zeros((h, w), dtype=bool)
    if not mask.any():
        mask[y0:y1 + 1, x0:x1 + 1] = True
    return image, (h, w), mask, bbox, sample["expression"]
