"""Run SAM3-official cgF1 evaluator on our cached SA-Co preds.

Pipeline:
  1. For each query, look up the cached generated PNG. If missing -> no preds.
  2. Run the configured decoder (HSV / Parse / Lab-km), encode each mask as
     compressed RLE in COCO result format with score = log1p(area).
  3. Write the merged COCO predictions JSON.
  4. Hand off to sam3_official.cgf1_eval.CGF1Evaluator with the three
     a/b/c annotator GT files (oracle setting).

    python evaluate/saco_eval_official.py \\
        --json-a /.../gold_attributes_merged_a_release_test.json \\
        --json-b /.../gold_attributes_merged_b_release_test.json \\
        --json-c /.../gold_attributes_merged_c_release_test.json \\
        --pred-dir output_saco_attrA/hsv_cfg12_n20/pred \\
        --decoder hsv \\
        --output output_saco_attrA/hsv_cfg12_n20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as cmask

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "evaluate"))
sys.path.insert(0, str(_HERE))
import codec  # noqa: E402
from data import load_queries  # noqa: E402


def decode_for_query(image: Image.Image, hw: tuple[int, int], decoder: str
                     ) -> list[tuple[np.ndarray, float]]:
    if decoder == "hsv":
        return codec.decode(image, hw, v_bg=30, s_min=60,
                             min_peak_frac=0.005, min_area=200)
    if decoder == "parse":
        return codec.decode_parse(image, hw, tau=14, theta_size=2e-4,
                                   theta_erosion=0.1, gamma=5.0, conn=16,
                                   min_area=200)
    if decoder == "lab":
        return codec.decode_lab(image, hw, k=10, spatial=0.0,
                                 downsample=4, min_area=200)
    if decoder == "binary":
        return codec.decode_binary(image, hw, v_thr=128, min_area=200)
    if decoder == "binary_inv":
        return codec.decode_binary(image, hw, v_thr=128,
                                    invert=True, min_area=200)
    raise ValueError(decoder)


def mask_to_coco_entry(mask: np.ndarray, image_id: int, score: float
                       ) -> dict:
    """Encode a (H,W) bool mask to a COCO result entry with compressed RLE."""
    fortran = np.asfortranarray(mask.astype(np.uint8))
    rle = cmask.encode(fortran)
    # pycocotools returns bytes for "counts"; COCO json wants utf-8 string
    rle["counts"] = rle["counts"].decode("ascii")
    bbox = cmask.toBbox(rle).tolist()
    area = float(cmask.area(rle))
    return {
        "image_id": int(image_id),
        "category_id": 1,
        "segmentation": rle,
        "score": float(score),
        "bbox": [float(x) for x in bbox],
        "area": area,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-a", required=True, help="GT json (annotator A)")
    ap.add_argument("--json-b", default=None, help="GT json (annotator B)")
    ap.add_argument("--json-c", default=None, help="GT json (annotator C)")
    ap.add_argument("--pred-dir", required=True,
                    help="cached prediction PNGs (filename = {image_id}__{slug}.png)")
    ap.add_argument("--output", required=True, help="where to write coco preds + results")
    ap.add_argument("--decoder", default="hsv",
                    choices=["hsv", "parse", "lab", "binary", "binary_inv"])
    ap.add_argument("--score-policy", default="log_area",
                    choices=["log_area", "uniform"])
    args = ap.parse_args()

    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = Path(args.pred_dir)

    # Load A-side queries (image_ids are the same across a/b/c so this is the
    # canonical iteration set; b/c are only used for oracle scoring inside SAM3).
    queries = load_queries(args.json_a, positives_only=False)
    print(f"loaded {len(queries)} queries from json-a")

    coco_preds: list[dict] = []
    n_cached, n_missing = 0, 0
    for q in queries:
        slug = "".join(c if c.isalnum() else "_" for c in q.text_input)[:40]
        png = pred_dir / f"{q.image_id}__{slug}.png"
        if not png.exists():
            n_missing += 1
            continue
        n_cached += 1
        gen = Image.open(png).convert("RGB")
        masks = decode_for_query(gen, (q.height, q.width), args.decoder)
        for m, s in masks:
            score = float(s) if args.score_policy == "log_area" else 1.0
            # SAM3 default threshold is 0.5; ensure all our preds clear it.
            if score < 0.5:
                score = 1.0
            coco_preds.append(mask_to_coco_entry(m, q.image_id, score))

    print(f"preds: cached={n_cached}  missing={n_missing}  "
          f"coco_entries={len(coco_preds)}")

    pred_json = out_dir / f"coco_preds_{args.decoder}.json"
    pred_json.write_text(json.dumps(coco_preds))
    print(f"wrote {pred_json}")

    # SAM3 evaluator
    from sam3_official.cgf1_eval import CGF1Evaluator
    gt_files = [args.json_a] + [p for p in (args.json_b, args.json_c) if p]
    print(f"running SAM3 CGF1Evaluator against {len(gt_files)} GT file(s)")
    evaluator = CGF1Evaluator(gt_path=gt_files, verbose=True, iou_type="segm")
    evaluator.evaluate(str(pred_json))

    # The evaluator stuffs results onto coco_evals[0].eval
    ev = evaluator.coco_evals[0].eval
    summary = {
        "decoder": args.decoder,
        "score_policy": args.score_policy,
        "n_queries": len(queries),
        "n_cached_preds": n_cached,
        "n_coco_entries": len(coco_preds),
        # eval is keyed with metric -> ndarray over IoU thresholds
        "cgF1_avg": float(np.mean(ev["cgF1"])),
        "cgF1@0.5":  float(ev["cgF1"][0]),
        "cgF1@0.75": float(ev["cgF1"][5]),
        "positive_micro_F1_avg":  float(np.mean(ev["positive_micro_F1"])),
        "positive_micro_F1@0.5":  float(ev["positive_micro_F1"][0]),
        "positive_micro_F1@0.75": float(ev["positive_micro_F1"][5]),
        "IL_MCC":      float(ev["IL_MCC"]),
        "IL_precision": float(ev["IL_precision"]),
        "IL_recall":    float(ev["IL_recall"]),
        "IL_F1":        float(ev["IL_F1"]),
    }
    (out_dir / f"results_{args.decoder}.json").write_text(
        json.dumps(summary, indent=2))
    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
