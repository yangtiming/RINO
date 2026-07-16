"""SA-Co/Gold loader: stream (image, NP) queries with decoded GT masks.

Each query is one (image, text_input) row from a SA-Co JSON. We group by
image so we can run the editor once per (image, NP), get back a colour map,
and decode into instance masks for that single noun phrase.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as cmask


@dataclass
class Query:
    image_id: int
    file_name: str          # relative, joined with images_root
    text_input: str         # the noun phrase, e.g. "action figure"
    width: int
    height: int
    is_positive: bool       # whether GT has any annotations for this image-NP
    masks: list[np.ndarray] = field(default_factory=list)  # decoded instance masks

    def load_image(self, images_root: Path) -> Image.Image:
        return Image.open(images_root / self.file_name).convert("RGB")


def _decode_rle(rle: dict) -> np.ndarray:
    """Decode a SA-Co RLE segmentation -> (H, W) bool mask."""
    counts = rle["counts"]
    if isinstance(counts, str):
        rle = {"counts": counts.encode("ascii"), "size": rle["size"]}
    return cmask.decode(rle).astype(bool)


def load_queries(
    json_path: str | Path, *, limit: int | None = None, positives_only: bool = False
) -> list[Query]:
    """Parse a SA-Co/Gold JSON into a list of Query objects, GT decoded."""
    d = json.loads(Path(json_path).read_text())
    anns_by_img: dict[int, list] = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    queries: list[Query] = []
    for img in d["images"]:
        anns = anns_by_img.get(img["id"], [])
        is_pos = bool(anns)
        if positives_only and not is_pos:
            continue
        q = Query(
            image_id=img["id"],
            file_name=img["file_name"],
            text_input=img["text_input"],
            width=img["width"],
            height=img["height"],
            is_positive=is_pos,
        )
        for a in anns:
            m = _decode_rle(a["segmentation"])
            q.masks.append(m)
        queries.append(q)
        if limit and len(queries) >= limit:
            break
    return queries
