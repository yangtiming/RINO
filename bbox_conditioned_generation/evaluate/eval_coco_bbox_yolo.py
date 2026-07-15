#!/usr/bin/env python3
"""Evaluate generated bbox-conditioned images with YOLOv8m + COCOeval.

Input is a generation results JSONL where each successful row contains an
`image_id` and an `output_path`. The script detects objects in generated images,
maps YOLO class names to COCO category ids, writes COCO-format detections, and
summarizes COCO bbox AP/AR against a scaled COCO GT JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-json", type=Path, required=True)
    parser.add_argument("--generation-results-jsonl", type=Path, required=True)
    parser.add_argument("--image-path-key", default="output_path")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--yolo-model", default="yolov8m.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--detections-json", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_output_path(repo_root: Path, output_path: str) -> Path:
    path = Path(output_path)
    if path.is_absolute():
        return path
    return repo_root / path


def image_id_from_row(row: dict[str, Any]) -> int:
    if "image_id" in row:
        return int(row["image_id"])
    match = re.search(r"_(\d+)\.(png|jpg|jpeg|webp)$", str(row.get("output_path", "")), re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot infer image_id from row: {row}")
    return int(match.group(1))


def build_coco_metadata(
    gt_json: Path,
) -> tuple[dict[str, int], dict[int, tuple[int, int]]]:
    gt = json.loads(gt_json.read_text(encoding="utf-8"))
    name_mapping = {}
    for category in gt["categories"]:
        name_mapping[str(category["name"]).lower()] = int(category["id"])
    image_sizes = {
        int(image["id"]): (int(image["width"]), int(image["height"]))
        for image in gt["images"]
    }
    return name_mapping, image_sizes


def normalize_name(name: str) -> str:
    normalized = name.lower().strip()
    aliases = {
        "airplane": "airplane",
        "aeroplane": "airplane",
        "motorbike": "motorcycle",
        "tvmonitor": "tv",
        "sofa": "couch",
        "pottedplant": "potted plant",
        "diningtable": "dining table",
    }
    return aliases.get(normalized, normalized)


def run_detection(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Missing dependency: install `ultralytics` in the eval environment.") from exc

    rows = [r for r in read_jsonl(args.generation_results_jsonl) if r.get("status") in (None, "ok")]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("No successful generation rows found.")

    coco_name_to_id, gt_image_sizes = build_coco_metadata(args.gt_json)
    model = YOLO(args.yolo_model)
    detections: list[dict[str, Any]] = []
    image_ids: list[int] = []
    missing_name_counts: dict[str, int] = {}

    for index, row in enumerate(rows):
        image_id = image_id_from_row(row)
        image_path_value = row.get(args.image_path_key)
        if image_path_value is None:
            raise KeyError(f"Row is missing image path key `{args.image_path_key}`: {row}")
        image_path = resolve_output_path(args.repo_root, str(image_path_value))
        if not image_path.exists():
            raise FileNotFoundError(f"Generated image not found: {image_path}")
        image_ids.append(image_id)
        print(f"[detect] {index + 1}/{len(rows)} image_id={image_id} {image_path}", flush=True)
        results = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            max_det=args.max_det,
            verbose=False,
        )
        result = results[0]
        if image_id not in gt_image_sizes:
            raise KeyError(f"image_id={image_id} is missing from GT metadata")
        gt_width, gt_height = gt_image_sizes[image_id]
        result_height, result_width = result.orig_shape
        scale_x = gt_width / float(result_width)
        scale_y = gt_height / float(result_height)
        names = result.names
        if result.boxes is None:
            continue
        xyxy = result.boxes.xyxy.detach().cpu().tolist()
        confs = result.boxes.conf.detach().cpu().tolist()
        classes = result.boxes.cls.detach().cpu().tolist()
        for box, score, cls in zip(xyxy, confs, classes, strict=True):
            yolo_name = names[int(cls)]
            coco_name = normalize_name(str(yolo_name))
            category_id = coco_name_to_id.get(coco_name)
            if category_id is None:
                missing_name_counts[coco_name] = missing_name_counts.get(coco_name, 0) + 1
                continue
            x0, y0, x1, y1 = [float(v) for v in box]
            x0 *= scale_x
            x1 *= scale_x
            y0 *= scale_y
            y1 *= scale_y
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)],
                    "score": float(score),
                }
            )

    meta = {
        "num_rows": len(rows),
        "num_image_ids": len(set(image_ids)),
        "num_detections": len(detections),
        "missing_yolo_names": missing_name_counts,
        "yolo_model": args.yolo_model,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "prediction_coordinates": "scaled from each generated image to GT width/height",
    }
    return detections, sorted(set(image_ids)), meta


def evaluate(args: argparse.Namespace, image_ids: list[int]) -> dict[str, Any]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Missing dependency: install `pycocotools` in the eval environment.") from exc

    detections = json.loads(args.detections_json.read_text(encoding="utf-8"))
    if not detections:
        return {
            "bbox_AP": 0.0,
            "bbox_AP50": 0.0,
            "bbox_AP75": 0.0,
            "bbox_AR_maxDets100": 0.0,
            "coco_stats": [0.0] * 12,
            "num_eval_images": len(image_ids),
            "note": "No detector outputs; COCOeval skipped and zero metrics returned.",
        }
    coco_gt = COCO(str(args.gt_json))
    coco_dt = coco_gt.loadRes(detections) if detections else coco_gt.loadRes([])
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = [float(x) for x in coco_eval.stats]
    return {
        "bbox_AP": stats[0],
        "bbox_AP50": stats[1],
        "bbox_AP75": stats[2],
        "bbox_AR_maxDets100": stats[8],
        "coco_stats": stats,
        "num_eval_images": len(image_ids),
    }


def main() -> None:
    args = parse_args()
    args.detections_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    detections, image_ids, meta = run_detection(args)
    args.detections_json.write_text(json.dumps(detections), encoding="utf-8")
    print(f"[done] detections: {len(detections)} -> {args.detections_json}", flush=True)

    summary = evaluate(args, image_ids)
    summary.update(meta)
    args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[done] summary -> {args.summary_json}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
