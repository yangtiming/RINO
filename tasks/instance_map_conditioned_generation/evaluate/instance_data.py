"""COCO val2017 instance-layout loader (instance masks -> control image).

The analogue of ``gen_semantic_segmentation/data.py``, but for the
InstanceDiffusion eval. Instead of a parquet ``control_seg`` column we build the
control map ourselves from the *custom* 512x512 ``instances_val2017.json`` (the
same annotation file ``eval_local.py`` consumes): each instance's RLE mask is
painted in a distinct color onto a black canvas, giving a color-coded instance
layout that Qwen-Image-Edit can repaint into a photo.

Per sample we expose:
    control : PIL RGB instance-layout map (512x512), the generation *control*
    image   : the original val2017 photo (GT target, for the compare strip)
    caption : COCO scene caption + the list of object class names
    objects : human-readable object list (e.g. "2 person, 1 dog")
    file_name / uid / global_index / total : meta

A global ``index`` addresses an image across the sorted COCO image-id list, in
the *same order* ``eval_local.py`` uses (``coco.getImgIds()`` sorted), so an
index here lines up with the eval's notion of image N.
"""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Resolved lazily so importing this module is cheap and env-agnostic.
_COCO = None
_MASK = None


def _coco_libs():
    global _COCO, _MASK
    if _COCO is None:
        from pycocotools import mask as mask_utils
        from pycocotools.coco import COCO

        _COCO, _MASK = COCO, mask_utils
    return _COCO, _MASK


# -----------------------------------------------------------------------------
# Color palette: one visually-distinct hue per instance slot. Generated with the
# golden-ratio hue walk so adjacent instances never share a near-identical color.
# -----------------------------------------------------------------------------
def _palette(n: int) -> list[tuple[int, int, int]]:
    cols = []
    h = 0.0
    for _ in range(max(1, n)):
        h = (h + 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.65, 1.0)
        cols.append((int(r * 255), int(g * 255), int(b * 255)))
    return cols


def make_a_sentence_count(names: list[str]) -> str:
    """\"2 person, 1 dog\" — a compact count summary of the class names."""
    from collections import Counter

    c = Counter(names)
    return ", ".join(f"{v} {k}" for k, v in c.items())


def resolve_out_size(
    json_size: tuple[int, int],
    orig_size: tuple[int, int] | None,
    mode: str,
    *,
    multiple: int = 16,
) -> tuple[int, int]:
    """Pick the (W, H) the control map / generation should use.

    ``mode``:
      * ``"json"``     — keep the annotation json's size (512x512 here).
      * ``"1024"`` etc — a square N x N (any int string).
      * ``"original"`` — restore the original COCO aspect ratio. ``orig_size``
        (the un-squished W,H) is scaled so its long edge matches the json's long
        edge, preserving aspect. Falls back to ``json_size`` if unknown.
      * ``"native"``   — use ``orig_size`` as-is (no scaling). Only rounds each
        dim to a multiple of ``multiple`` for the diffusion pipeline. Falls
        back to ``json_size`` if unknown.
    Both dims are rounded to a multiple of ``multiple`` (diffusion pipelines
    need dims divisible by 16).
    """

    def _round(w: float, h: float) -> tuple[int, int]:
        rw = max(multiple, round(w / multiple) * multiple)
        rh = max(multiple, round(h / multiple) * multiple)
        return rw, rh

    if mode == "json":
        return _round(*json_size)
    if mode == "original":
        if not orig_size:
            return _round(*json_size)
        ow, oh = orig_size
        target = max(json_size)  # 512 -> long edge
        scale = target / max(ow, oh)
        return _round(ow * scale, oh * scale)
    if mode == "native":
        if not orig_size:
            return _round(*json_size)
        return _round(*orig_size)
    # numeric square, e.g. "1024"
    try:
        n = int(mode)
    except ValueError:
        raise ValueError(f"bad resolution mode {mode!r}; use json|original|native|<int>")
    return _round(n, n)


class CocoInstanceData:
    """Reads the custom COCO val2017 json and renders instance-layout controls.

    Mirrors ``eval_local.py``'s ordering (sorted image ids) so ``global_index``
    is consistent between the two pipelines.
    """

    def __init__(
        self,
        ann_file: str,
        *,
        caption_file: str | None = None,
        image_dir: str | None = None,
        orig_ann_file: str | None = None,
        max_objs: int = 30,
    ) -> None:
        COCO, _ = _coco_libs()
        self.coco = COCO(ann_file)
        self.caption_coco = COCO(caption_file) if caption_file else None
        self.image_dir = Path(image_dir) if image_dir else None
        self.max_objs = max_objs
        self.image_ids = sorted(self.coco.getImgIds())
        # Optional original (un-squished) dims, for resolution="original"/"native".
        # straight from the json's image entries — no need to load the masks.
        self._orig_dims: dict[int, tuple[int, int]] = {}
        if orig_ann_file:
            import json as _json

            with open(orig_ann_file) as fh:
                for im in _json.load(fh)["images"]:
                    self._orig_dims[im["id"]] = (im["width"], im["height"])

    def __len__(self) -> int:
        return len(self.image_ids)

    # --- control-map rendering ------------------------------------------------
    def _ann_to_mask(self, ann: dict, h: int, w: int) -> np.ndarray:
        _, mask_utils = _coco_libs()
        seg = ann["segmentation"]
        if isinstance(seg, list):  # polygon
            rles = mask_utils.frPyObjects(seg, h, w)
            rle = mask_utils.merge(rles)
        elif isinstance(seg["counts"], list):  # uncompressed RLE
            rle = mask_utils.frPyObjects(seg, h, w)
        else:  # compressed RLE
            rle = seg
        return mask_utils.decode(rle).astype(bool)

    def _paint_styles(
        self,
        canvas: np.ndarray,
        anns: list[dict],
        cols: list[tuple[int, int, int]],
        styles: list[str],
        *,
        src_size: tuple[int, int],
        draw_labels: bool,
    ) -> Image.Image:
        """Paint the requested ``styles`` (any of mask/box) onto ``canvas``.

        ``mask`` fills each instance polygon/RLE in its color; ``box`` strokes
        the bbox outline. Passing both draws masks first, then box outlines on
        top — the combined single-image control. Returns the rendered PIL image.

        ``src_size`` is the (W, H) the annotations are encoded at (the json's
        512x512); the canvas may be larger/other-aspect, so masks are decoded at
        the source size then NEAREST-resized, and box coords scaled, to fit it.
        """
        ch, cw = canvas.shape[:2]
        sw, sh = src_size
        sx, sy = cw / sw, ch / sh
        if "mask" in styles:
            for i, ann in enumerate(anns):
                m = self._ann_to_mask(ann, sh, sw)  # bool at source size
                if (cw, ch) != (sw, sh):
                    m = np.asarray(
                        Image.fromarray(m).resize((cw, ch), Image.NEAREST)
                    ).astype(bool)
                canvas[m] = np.array(cols[i], dtype=np.uint8)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        line_w = max(2, round(3 * max(sx, sy)))
        if "box" in styles:
            for i, ann in enumerate(anns):
                x, y, bw, bh = ann["bbox"]
                draw.rectangle(
                    [x * sx, y * sy, (x + bw) * sx, (y + bh) * sy],
                    outline=cols[i],
                    width=line_w,
                )
        if draw_labels:
            cat_ids = [a["category_id"] for a in anns]
            names = {c["id"]: c["name"] for c in self.coco.loadCats(cat_ids)}
            try:
                font = ImageFont.load_default()
            except Exception:  # noqa: BLE001
                font = None
            for i, ann in enumerate(anns):
                x, y, _, _ = ann["bbox"]
                draw.text(
                    (x * sx + 1, max(0, y * sy - 10)),
                    names.get(ann["category_id"], "?"),
                    fill=cols[i],
                    font=font,
                )
        return img

    def _render_controls(
        self,
        anns: list[dict],
        img_info: dict,
        *,
        styles: list[str],
        combine: bool,
        draw_labels: bool,
        bg: str,
        out_size: tuple[int, int],
    ) -> list[Image.Image]:
        """Render control map(s) for the given styles at ``out_size`` (W, H).

        ``combine=True``  -> one image with every style overlaid (returns [img]).
        ``combine=False`` -> one image per style (returns [img_per_style...]),
        all fed to the model together as multi-reference inputs.
        Single-style requests always return a one-element list.
        """
        src_size = (img_info["width"], img_info["height"])
        cw, ch = out_size
        base = (0, 0, 0) if bg == "black" else (255, 255, 255)
        cols = _palette(len(anns))
        groups = [styles] if (combine or len(styles) == 1) else [[s] for s in styles]
        out = []
        for grp in groups:
            canvas = np.full((ch, cw, 3), base, dtype=np.uint8)
            out.append(
                self._paint_styles(
                    canvas, anns, cols, grp, src_size=src_size, draw_labels=draw_labels
                )
            )
        return out

    # --- target photo ---------------------------------------------------------
    def _load_target(self, file_name: str, size: tuple[int, int]) -> Image.Image | None:
        if self.image_dir is None:
            return None
        p = self.image_dir / file_name
        if not p.exists():
            return None
        return Image.open(p).convert("RGB").resize(size, Image.BILINEAR)

    # --- sample builder -------------------------------------------------------
    def build(
        self,
        index: int,
        *,
        styles: list[str] | None = None,
        combine: bool = True,
        draw_labels: bool = False,
        bg: str = "black",
        use_captions: bool = True,
        want_image: bool = True,
        resolution: str = "json",
    ) -> dict[str, Any]:
        styles = styles or ["mask"]
        total = len(self.image_ids)
        if not 0 <= index < total:
            raise IndexError(f"index {index} out of range [0, {total})")
        img_id = self.image_ids[index]
        img_info = self.coco.loadImgs([img_id])[0]
        ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)[: self.max_objs]

        json_size = (img_info["width"], img_info["height"])
        out_size = resolve_out_size(
            json_size, self._orig_dims.get(img_id), resolution
        )

        controls = self._render_controls(
            anns,
            img_info,
            styles=styles,
            combine=combine,
            draw_labels=draw_labels,
            bg=bg,
            out_size=out_size,
        )

        cat_ids = [a["category_id"] for a in anns]
        cats = self.coco.loadCats(cat_ids)
        cat_names = [c["name"] for c in cats]
        objects = make_a_sentence_count(cat_names) if cat_names else "nothing"

        caption = ""
        if use_captions and self.caption_coco is not None:
            cap_ids = self.caption_coco.getAnnIds(imgIds=[img_id], iscrowd=None)
            caps = self.caption_coco.loadAnns(cap_ids)
            if caps:
                caption = caps[0]["caption"].strip()

        target = (
            self._load_target(img_info["file_name"], controls[0].size)
            if want_image
            else None
        )

        return {
            "controls": controls,  # list: 1 image (combine/single) or N (separate)
            "control": controls[0],  # convenience: the first/only control map
            "image": target,
            "caption": caption,
            "objects": objects,
            "n_instances": len(anns),
            "out_size": out_size,  # (W, H) the controls/generation use
            "file_name": img_info["file_name"],
            "uid": Path(img_info["file_name"]).stem,
            "global_index": index,
            "image_id": img_id,
            "total": total,
        }

    def iter_samples(self, indices: list[int] | None = None, **kw):
        idxs = range(len(self)) if indices is None else indices
        for i in idxs:
            yield self.build(i, **kw)
