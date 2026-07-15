"""Zero-shot SA-Co/Gold instance segmentation.

For each (image, NP) query we ask the editor to paint every instance of the
NP a distinct solid colour against pure black. We decode the colour map back
into instance masks and score pmF1 (10 IoU thresholds, micro-F1).

    export DATA_ROOT=/path/to/SACo-Gold
    python evaluate/run.py --model Qwen/Qwen-Image-Edit-2511 \
        --json $DATA_ROOT/gold_attributes_merged_a_release_test.json \
        --images $DATA_ROOT/images/metaclip/metaclip-images \
        --max-samples 50

A second mode evaluates pre-cached predictions without loading the model:
    python evaluate/run.py --json ... --images ... --eval-only \
        --output ./output/saco_attributes_a
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))

import codec  # noqa: E402
from data import load_queries  # noqa: E402
from metrics import pmf1  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("saco")


_PROMPT_PATH = _HERE / "prompt.txt"
_PROMPT = _PROMPT_PATH.read_text().strip()
_PROMPT_DIFF_PATH = _HERE / "prompt_diff.txt"
_PROMPT_DIFF = _PROMPT_DIFF_PATH.read_text().strip() if _PROMPT_DIFF_PATH.exists() else _PROMPT


def build_prompt(noun_phrase: str, *, decoder: str = "hsv") -> str:
    template = _PROMPT_DIFF if decoder == "diff" else _PROMPT
    return template.format(np=noun_phrase)


def decode_for_query(image: Image.Image, hw: tuple[int, int], decoder: str,
                     *, original: Image.Image | None = None,
                     diff_thr: int = 40,
                     ) -> list[np.ndarray]:
    """Run the chosen decoder, return list of bool masks (drop score).

    ``decoder='diff'`` needs the original image too (passed as ``original``);
    every other decoder ignores it.
    """
    if decoder == "diff":
        if original is None:
            raise ValueError("decoder='diff' requires the original image")
        masks = codec.decode_diff(original, image, hw,
                                   thr_l1=diff_thr, min_area=200)
    elif decoder == "hsv":
        masks = codec.decode(image, hw, v_bg=30, s_min=60,
                             min_peak_frac=0.005, min_area=200)
    elif decoder == "parse":
        masks = codec.decode_parse(image, hw, tau=14, theta_size=2e-4,
                                   theta_erosion=0.1, gamma=5.0, conn=16,
                                   min_area=200)
    elif decoder == "lab":
        masks = codec.decode_lab(image, hw, k=10, spatial=0.0,
                                  downsample=4, min_area=200)
    elif decoder == "binary":
        masks = codec.decode_binary(image, hw, v_thr=128, min_area=200)
    elif decoder == "binary_inv":
        masks = codec.decode_binary(image, hw, v_thr=128,
                                     invert=True, min_area=200)
    elif decoder == "red":
        masks = codec.decode_red(image, hw, r_thr=128, margin=50, min_area=200)
    else:
        raise ValueError(decoder)
    return [m for m, _ in masks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="SA-Co/Gold subset JSON")
    ap.add_argument("--images", required=True, help="Image root, joined with file_name")
    ap.add_argument("--output", "-o", required=True, help="Output dir for pred caches + results")
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--backend", default="qwen")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--decoder", default="hsv",
                    choices=["hsv", "parse", "lab", "binary",
                              "binary_inv", "red", "diff"])
    ap.add_argument("--diff-thr", type=int, default=40,
                    help="L∞ RGB threshold for --decoder diff")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N queries (after positives-only filter)")
    ap.add_argument("--positives-only", action="store_true",
                    help="skip negative NPs (no GT) — useful for quick recall checks")
    ap.add_argument("--uniform-sample", type=int, default=None,
                    help="evenly sample N queries from the full split "
                         "(preserves natural pos/neg ratio); applied before "
                         "--offset / --max-samples for sharding")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip generation, only re-decode + score cached preds")
    ap.add_argument("--official-eval", action="store_true",
                    help="also run the SAM3 official cgF1/IL_MCC/pmF1 evaluator")
    ap.add_argument("--json-b", default=None,
                    help="annotator B GT json (for oracle official eval)")
    ap.add_argument("--json-c", default=None,
                    help="annotator C GT json (for oracle official eval)")
    args = ap.parse_args()

    out_dir = Path(args.output)
    pred_dir = out_dir / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if args.uniform_sample is not None:
        full = load_queries(args.json, positives_only=args.positives_only)
        idx = np.linspace(0, len(full) - 1, args.uniform_sample, dtype=int)
        queries = [full[int(i)] for i in idx]
        log.info("uniform_sample=%d  from full=%d (positives_only=%s)",
                 args.uniform_sample, len(full), args.positives_only)
    else:
        queries = load_queries(args.json,
                               limit=(args.offset + args.max_samples)
                                      if args.max_samples is not None else None,
                               positives_only=args.positives_only)
    if args.offset:
        queries = queries[args.offset:]
    if args.uniform_sample is not None and args.max_samples is not None:
        queries = queries[:args.max_samples]
    n_pos = sum(1 for q in queries if q.is_positive)
    log.info("queries=%d (pos=%d neg=%d)  decoder=%s",
             len(queries), n_pos, len(queries) - n_pos, args.decoder)

    images_root = Path(args.images)

    model = None
    if not args.eval_only:
        from core import build_model  # type: ignore
        model = build_model(args.backend, model_path=args.model,
                            device=args.device, steps=args.steps,
                            true_cfg_scale=args.cfg, seed=args.seed)

    from tqdm.auto import tqdm
    per_query = []
    n_gen, n_cached = 0, 0
    t0 = time.time()
    for q in tqdm(queries, desc="saco"):
        # Cache key includes image_id + NP (NPs vary per row, same image can recur)
        np_slug = "".join(c if c.isalnum() else "_" for c in q.text_input)[:40]
        cache = pred_dir / f"{q.image_id}__{np_slug}.png"
        image: Image.Image | None = None
        if cache.exists():
            gen = Image.open(cache).convert("RGB")
            n_cached += 1
        else:
            if model is None:
                # eval-only mode but no cache -> skip (counts as empty pred)
                per_query.append(([], q.masks))
                continue
            image = q.load_image(images_root)
            prompt = build_prompt(q.text_input, decoder=args.decoder)
            gen = model.edit(image, prompt)
            gen.save(cache)
            n_gen += 1
        if args.decoder == "diff" and image is None:
            image = q.load_image(images_root)
        pred_masks = decode_for_query(gen, (q.height, q.width), args.decoder,
                                       original=image, diff_thr=args.diff_thr)
        per_query.append((pred_masks, q.masks))

    elapsed = time.time() - t0
    score, per_thr = pmf1(per_query)
    log.info("pmF1=%.4f  (gen=%d cached=%d  elapsed=%.1fs)",
             score, n_gen, n_cached, elapsed)
    log.info("per-thr F1: " + " ".join(f"{f*100:.2f}" for f in per_thr))

    res = {
        "pmf1": score,
        "per_threshold_f1": [float(f) for f in per_thr],
        "n_queries": len(queries),
        "n_positive": n_pos,
        "n_generated": n_gen,
        "n_cached": n_cached,
        "decoder": args.decoder,
        "model": args.model,
        "steps": args.steps,
        "cfg": args.cfg,
        "json": args.json,
        "elapsed_sec": round(elapsed, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log.info("saved -> %s", out_dir / "results.json")

    if args.official_eval:
        from pycocotools import mask as cmask
        from sam3_official.cgf1_eval import CGF1Evaluator

        log.info("running official SAM3 cgF1/IL_MCC/pmF1 evaluator ...")
        coco_preds = []
        for (pms, _), q in zip(per_query, queries):
            for m in pms:
                fortran = np.asfortranarray(m.astype(np.uint8))
                rle = cmask.encode(fortran)
                rle["counts"] = rle["counts"].decode("ascii")
                area = float(cmask.area(rle))
                coco_preds.append({
                    "image_id": int(q.image_id),
                    "category_id": 1,
                    "segmentation": rle,
                    "score": max(float(np.log1p(int(m.sum()))), 0.5),
                    "bbox": [float(x) for x in cmask.toBbox(rle).tolist()],
                    "area": area,
                })
        coco_path = out_dir / f"coco_preds_{args.decoder}.json"
        coco_path.write_text(json.dumps(coco_preds))
        log.info("wrote %s (%d entries)", coco_path, len(coco_preds))

        # Restrict GT to image_ids we actually ran. Without this, every
        # un-touched query in the full split counts as FN and dilutes
        # cgF1 / pmF1 / IL_recall to ~0.
        run_ids = {int(q.image_id) for q in queries}
        gt_paths = [args.json] + [p for p in (args.json_b, args.json_c) if p]
        gt_dir = out_dir / "gt_subset"; gt_dir.mkdir(exist_ok=True)
        gt_files = []
        for p in gt_paths:
            full = json.loads(Path(p).read_text())
            sub = {
                "info": full.get("info", {}),
                "categories": full.get("categories", []),
                "licenses": full.get("licenses", []),
                "images": [im for im in full.get("images", [])
                           if int(im["id"]) in run_ids],
                "annotations": [an for an in full.get("annotations", [])
                                if int(an["image_id"]) in run_ids],
            }
            sub_path = gt_dir / Path(p).name
            sub_path.write_text(json.dumps(sub))
            log.info("  GT subset %s: %d images / %d annotations",
                     sub_path.name, len(sub["images"]), len(sub["annotations"]))
            gt_files.append(str(sub_path))

        log.info("CGF1Evaluator over %d GT file(s) (subset to %d image_ids)",
                 len(gt_files), len(run_ids))
        ev = CGF1Evaluator(gt_path=gt_files, verbose=True, iou_type="segm")
        ev.evaluate(str(coco_path))
        e = ev.coco_evals[0].eval
        official = {
            "cgF1_avg":              float(np.mean(e["cgF1"])),
            "cgF1@0.5":              float(e["cgF1"][0]),
            "cgF1@0.75":             float(e["cgF1"][5]),
            "positive_micro_F1_avg": float(np.mean(e["positive_micro_F1"])),
            "positive_micro_F1@0.5": float(e["positive_micro_F1"][0]),
            "positive_micro_F1@0.75":float(e["positive_micro_F1"][5]),
            "positive_macro_F1_avg": float(np.mean(e["positive_macro_F1"])),
            "positive_macro_F1@0.5": float(e["positive_macro_F1"][0]),
            "IL_MCC":                float(e["IL_MCC"]),
            "IL_precision":          float(e["IL_precision"]),
            "IL_recall":             float(e["IL_recall"]),
            "IL_F1":                 float(e["IL_F1"]),
            "n_coco_entries":        len(coco_preds),
            "n_gt_files":            len(gt_files),
        }
        (out_dir / "results_official.json").write_text(
            json.dumps(official, indent=2))
        log.info("OFFICIAL  cgF1=%.4f  pmF1=%.4f  IL_MCC=%.4f",
                 official["cgF1_avg"], official["positive_micro_F1_avg"],
                 official["IL_MCC"])
        log.info("saved -> %s", out_dir / "results_official.json")


if __name__ == "__main__":
    main()
