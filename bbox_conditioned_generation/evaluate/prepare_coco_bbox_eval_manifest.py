#!/usr/bin/env python3
"""Prepare COCO2017 bbox-generation evaluation metadata.

This script is for the formal RINO bbox-generation harness, not the earlier
smoke-only subset. It keeps the evaluation geometry explicit by scaling COCO
boxes to a fixed square canvas and writing both a JSONL generation manifest and
a COCO-format ground-truth file for AP/AR evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Pillow is required. Install it with `python -m pip install pillow`.") from exc


ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
VAL_IMAGE_URL = "http://images.cocodataset.org/val2017/{file_name}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Experiment root.",
    )
    parser.add_argument("--target-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--limit", type=int, default=None, help="Optional sanity subset size.")
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Optional suffix for manifest/GT filenames. Defaults to full or limitN.",
    )
    parser.add_argument("--min-box-area", type=float, default=0.0)
    parser.add_argument(
        "--label-mode",
        choices=("text", "none"),
        default="text",
        help="Whether to draw category names inside the RGB condition map.",
    )
    parser.add_argument(
        "--download-images",
        action="store_true",
        help="Download real COCO val images for FID/KID/reference inspection.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def download(url: str, path: Path, retries: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(1, retries + 1):
        try:
            print(f"[download] {url} -> {path}", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response:
                with tmp_path.open("wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            tmp_path.replace(path)
            return
        except (urllib.error.URLError, TimeoutError) as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == retries:
                raise
            sleep_s = 2**attempt
            print(f"[retry {attempt}/{retries}] {exc}; sleeping {sleep_s}s", flush=True)
            time.sleep(sleep_s)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def color_for_category(category_id: int) -> tuple[int, int, int]:
    rng = random.Random(category_id * 1009)
    return (
        64 + rng.randrange(160),
        64 + rng.randrange(160),
        64 + rng.randrange(160),
    )


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: tuple[int, int, int]) -> None:
    try:
        font = ImageFont.load_default()
    except OSError:
        font = None
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 2
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=(0, 0, 0),
    )
    draw.text((x, y), text, fill=fill, font=font)


def scaled_bbox_xywh(
    bbox: list[float],
    src_width: int,
    src_height: int,
    target_size: int,
) -> list[float]:
    sx = target_size / float(src_width)
    sy = target_size / float(src_height)
    x, y, w, h = bbox
    x0 = max(0.0, x * sx)
    y0 = max(0.0, y * sy)
    x1 = min(float(target_size), (x + w) * sx)
    y1 = min(float(target_size), (y + h) * sy)
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def render_condition(
    target_size: int,
    anns: list[dict[str, Any]],
    categories: dict[int, str],
    output_path: Path,
    label_mode: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    line_w = max(2, round(math.sqrt(target_size * target_size) / 220))

    for ann in anns:
        x, y, w, h = ann["bbox_eval_xywh"]
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(target_size - 1, int(round(x + w)))
        y1 = min(target_size - 1, int(round(y + h)))
        cat_id = int(ann["category_id"])
        color = color_for_category(cat_id)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=line_w)
        if label_mode == "text":
            draw_label(draw, (x0 + 3, max(1, y0 + 3)), categories[cat_id], color)

    canvas.save(output_path)


def build_prompt(class_counts: dict[str, int], caption: str) -> str:
    class_summary = ", ".join(f"{count} {name}" for name, count in sorted(class_counts.items()))
    return (
        "Generate a realistic natural image that follows the provided bounding-box layout. "
        "Use the listed object categories and counts. "
        f"Objects: {class_summary}. Caption: {caption}"
    )


def main() -> None:
    args = parse_args()
    root = args.root
    data_root = root / "data" / "coco2017"
    ann_zip = data_root / "annotations_trainval2017.zip"
    ann_dir = data_root / "annotations"
    image_dir = data_root / "val2017"
    eval_root = root / "experiments" / "bbox_coco2017" / "official"
    condition_dir = eval_root / f"conditions_{args.target_size}_{args.label_mode}"
    output_tag = args.output_tag or (f"limit{args.limit}" if args.limit is not None else "full")
    manifest_path = eval_root / f"manifest_coco2017_val_{args.target_size}_{args.label_mode}_{output_tag}.jsonl"
    gt_path = eval_root / f"gt_coco2017_val_{args.target_size}_{output_tag}.json"

    if manifest_path.exists() and gt_path.exists() and not args.overwrite:
        print(f"[skip] existing manifest: {manifest_path}", flush=True)
        print(f"[skip] existing gt: {gt_path}", flush=True)
        return

    data_root.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    download(ANNOTATIONS_URL, ann_zip)
    if not (ann_dir / "instances_val2017.json").exists():
        print(f"[extract] {ann_zip} -> {data_root}", flush=True)
        with zipfile.ZipFile(ann_zip) as zf:
            for name in ("annotations/instances_val2017.json", "annotations/captions_val2017.json"):
                zf.extract(name, data_root)

    instances = load_json(ann_dir / "instances_val2017.json")
    captions = load_json(ann_dir / "captions_val2017.json")
    categories = {int(c["id"]): c["name"] for c in instances["categories"]}
    images = {int(img["id"]): img for img in instances["images"]}

    captions_by_image: dict[int, list[str]] = {}
    for cap in captions["annotations"]:
        captions_by_image.setdefault(int(cap["image_id"]), []).append(cap["caption"].strip())

    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in instances["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w <= 1 or h <= 1 or w * h < args.min_box_area:
            continue
        image_id = int(ann["image_id"])
        img = images[image_id]
        bbox_eval = scaled_bbox_xywh(ann["bbox"], int(img["width"]), int(img["height"]), args.target_size)
        if bbox_eval[2] <= 1 or bbox_eval[3] <= 1:
            continue
        anns_by_image.setdefault(image_id, []).append(
            {
                **ann,
                "bbox_eval_xywh": bbox_eval,
                "area_eval": bbox_eval[2] * bbox_eval[3],
            }
        )

    selected_ids = sorted(
        image_id
        for image_id in images
        if image_id in anns_by_image and image_id in captions_by_image
    )
    if args.limit is not None:
        selected_ids = selected_ids[: args.limit]

    records: list[dict[str, Any]] = []
    gt_images: list[dict[str, Any]] = []
    gt_annotations: list[dict[str, Any]] = []
    next_ann_id = 1

    for index, image_id in enumerate(selected_ids):
        img = images[image_id]
        file_name = img["file_name"]
        if args.download_images:
            download(VAL_IMAGE_URL.format(file_name=file_name), image_dir / file_name)

        anns = sorted(anns_by_image[image_id], key=lambda a: (a["category_id"], a["bbox"][0], a["bbox"][1]))
        condition_path = condition_dir / file_name
        render_condition(args.target_size, anns, categories, condition_path, args.label_mode)

        gt_images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": args.target_size,
                "height": args.target_size,
            }
        )

        class_counts: dict[str, int] = {}
        objects = []
        for ann in anns:
            category_id = int(ann["category_id"])
            category = categories[category_id]
            class_counts[category] = class_counts.get(category, 0) + 1
            bbox_eval = [float(v) for v in ann["bbox_eval_xywh"]]
            gt_annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox_eval,
                    "area": float(ann["area_eval"]),
                    "iscrowd": 0,
                }
            )
            next_ann_id += 1
            objects.append(
                {
                    "category_id": category_id,
                    "category": category,
                    "bbox_original_xywh": [float(v) for v in ann["bbox"]],
                    "bbox_eval_xywh": bbox_eval,
                    "area_eval": float(ann["area_eval"]),
                }
            )

        caption = captions_by_image[image_id][0]
        records.append(
            {
                "run_id": "bbox_coco2017_official",
                "task": "bbox_generation",
                "dataset": "coco2017_val",
                "sample_index": index,
                "image_id": image_id,
                "file_name": file_name,
                "source_width": int(img["width"]),
                "source_height": int(img["height"]),
                "target_width": args.target_size,
                "target_height": args.target_size,
                "source_image_path": str(image_dir / file_name),
                "condition_path": str(condition_path),
                "condition_label_mode": args.label_mode,
                "caption": caption,
                "prompt": build_prompt(class_counts, caption),
                "objects": objects,
            }
        )

    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    gt = {
        "images": gt_images,
        "annotations": gt_annotations,
        "categories": instances["categories"],
    }
    gt_path.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")

    print(f"[done] records: {len(records)} -> {manifest_path}", flush=True)
    print(f"[done] gt annotations: {len(gt_annotations)} -> {gt_path}", flush=True)
    print(f"[done] conditions: {condition_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
