"""Per-class detection + instance segmentation on COCO val2017 (80 classes).

For each (image, present_class) we run the editor with a binary-silhouette
prompt for that single class, decode the white blobs into instances via
``codec.decode_binary_open``, and concatenate per-image predictions into a
joint pool that's scored against both bbox and mask GT.

    python evaluate/run_perclass_coco.py --model /ckpt/Qwen-Image-Edit-2511 \\
        --data $DATA_ROOT --max-samples 100

Outputs under ``output/<model-tag>_detection_perclass_coco/``:
    pred/<image_id>__<class_safe>.png       cached generated PNG
    pred/<image_id>__<class_safe>_prompt.txt
    vis/<image_id>_compare.png              [input | GT box | pred box | pred mask]
    results[_shardN].json                   box/mask AP50, AP, per-class breakdowns
"""

from __future__ import annotations

import argparse
import colorsys
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))

from core import available, build_model  # noqa: E402

import codec  # noqa: E402
import data_coco as data  # noqa: E402
import metrics_coco as M  # noqa: E402
from palette_coco import COCO_CLASSES, COCO_VIS_COLOURS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("det_pc_coco")


_PERCLASS_TEMPLATE = (_HERE / "prompt_perclass.txt").read_text(encoding="utf-8").strip()


def _build_perclass_prompt(cls_name: str, n_instances: int) -> str:
    s = "" if n_instances == 1 else "s"
    is_are = "is" if n_instances == 1 else "are"
    return _PERCLASS_TEMPLATE.format(
        cls=cls_name, n=n_instances, s=s, is_are=is_are,
    )


def _slug(s: str) -> str:
    """Filesystem-safe class name (e.g. 'wine glass' -> 'wine_glass')."""
    return "".join(c if c.isalnum() else "_" for c in s)


def _shard(n, shard_id, n_shards, limit, *, uniform_order=True, seed=0):
    """Yield this shard's indices into the sample list.

    With ``uniform_order=True`` (default) we shuffle the [0..n) index list
    deterministically with ``seed`` before sharding. That way any prefix of
    the iteration on the combined-shard view is a uniform random sample of
    the full dataset — useful when the user expects to kill the run early
    and still want the cached pred PNGs to be representative.
    """
    idx = list(range(n))
    if uniform_order:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _uniform_shard(n_total, n_pick, shard_id, n_shards, limit):
    """Pick ``n_pick`` evenly-spaced indices from [0, n_total), then shard."""
    idx = np.linspace(0, n_total - 1, n_pick, dtype=int).tolist()
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _draw_boxes(img: Image.Image, boxes, labels, colours, width=3) -> Image.Image:
    out = img.copy()
    drw = ImageDraw.Draw(out)
    for (x0, y0, x1, y1), lab, col in zip(boxes, labels, colours):
        drw.rectangle([x0, y0, x1, y1], outline=col, width=width)
        drw.text((x0 + 2, max(0, y0 - 11)), lab, fill=col)
    return out


def _colourize_masks(masks: list[np.ndarray], hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for i, m in enumerate(masks):
        h_val = (i * 0.6180339887498949) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h_val, 0.85, 0.95)
        col = np.array([int(r * 255), int(g * 255), int(b * 255)], dtype=np.uint8)
        out[m] = col
    return out


def evaluate(model, samples, indices, out_dir, *, min_area, vis):
    pred_dir = out_dir / "pred"
    vis_dir = out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    from tqdm.auto import tqdm

    eval_samples = []
    for i in tqdm(indices, desc="det_pc_coco"):
        sample = samples[i]
        img_path, image_id, _, _, _anns = sample
        image, (h, w), gt = data.load(sample)
        present = data.present_classes(gt)
        if not present:
            continue

        all_preds = []  # list of (class_idx, mask, bbox, score)
        # GT count per present class — fed into the prompt AND used to cap
        # the number of post-decode survivors (top-N by score) for that class.
        gt_count: dict[int, int] = {}
        for gc, _, _, crowd in gt:
            if crowd:
                continue
            gt_count[gc] = gt_count.get(gc, 0) + 1
        for c in present:
            cls_name = COCO_CLASSES[c]
            slug = _slug(cls_name)
            n_inst = max(gt_count.get(c, 1), 1)
            prompt = _build_perclass_prompt(cls_name, n_inst)
            cache_img = pred_dir / f"{image_id:012d}__{slug}.png"
            (pred_dir / f"{image_id:012d}__{slug}_prompt.txt").write_text(
                prompt, encoding="utf-8"
            )
            if cache_img.exists():
                gen = Image.open(cache_img).convert("RGB")
            else:
                gen = model.edit(image, prompt)
                gen.save(cache_img)
            for mask, bb, score in codec.decode_binary_open(
                gen, (h, w), v_thr=80, erosion_iters=1,
                dilation_iters=1, min_area=min_area,
            ):
                all_preds.append((c, mask, bb, score))

        pred_boxes = [(c, bb, sc) for c, _, bb, sc in all_preds]
        pred_masks = [(c, m, sc) for c, m, _, sc in all_preds]
        gt_boxes = [(c, bb, crowd) for c, _, bb, crowd in gt]
        gt_masks = [(c, m, crowd) for c, m, _, crowd in gt]

        if vis:
            gt_box_img = _draw_boxes(
                image,
                [bb for _, _, bb, _ in gt],
                [COCO_CLASSES[c] + ("*" if cr else "") for c, _, _, cr in gt],
                [COCO_VIS_COLOURS[c] for c, _, _, _ in gt],
            )
            pred_box_img = _draw_boxes(
                image,
                [bb for _, _, bb, _ in all_preds],
                [f"{COCO_CLASSES[c]}:{sc:.1f}" for c, _, _, sc in all_preds],
                [COCO_VIS_COLOURS[c] for c, _, _, _ in all_preds],
            )
            pred_mask_strip = _colourize_masks([m for _, m, _, _ in all_preds], (h, w))
            strip = np.concatenate([
                np.asarray(image),
                np.asarray(gt_box_img),
                np.asarray(pred_box_img),
                pred_mask_strip,
            ], axis=1)
            Image.fromarray(strip).save(vis_dir / f"{image_id:012d}_compare.png")

        eval_samples.append({
            "pred_boxes": pred_boxes,
            "pred_masks": pred_masks,
            "gt_boxes": gt_boxes,
            "gt_masks": gt_masks,
        })
    return eval_samples


def _log_results(d):
    box, mask = d["box"], d["mask"]
    log.info("BOX   AP50=%.4f  AP=%.4f  (%d classes)",
             box["ap50"], box["ap"], box["n_classes_with_support"])
    log.info("MASK  AP50=%.4f  AP=%.4f  (%d classes)",
             mask["ap50"], mask["ap"], mask["n_classes_with_support"])


def main():
    ap = argparse.ArgumentParser(description="Per-class zero-shot COCO val2017 detection + instance segmentation")
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--data", help="COCO root with images/val2017/ and annotations/annotations/instances_val2017.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="cap total samples after sharding (debug)")
    ap.add_argument("--uniform-sample", type=int, default=None,
                    help="evenly sample N images from the full split before sharding "
                         "(canonical way to get representative subset on COCO)")
    ap.add_argument("--no-uniform-order", dest="uniform_order",
                    action="store_false", default=True,
                    help="disable the default deterministic shuffle that makes "
                         "every iteration prefix a uniform random sample")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=12.0)
    ap.add_argument("--min-area", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    args = ap.parse_args()

    default_out = Path(__file__).resolve().parents[1] / "output"
    tag = Path(args.model.rstrip("/")).name + "_detection_perclass_coco"
    out_dir = (Path(args.output) if args.output else default_out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = data.discover(args.data, split=args.split)
    if args.uniform_sample is not None:
        indices = _uniform_shard(len(samples), args.uniform_sample,
                                  args.shard_id, args.n_shards, args.max_samples)
        log.info("data=%s split=%s total=%d  uniform_sample=%d  shard=%d/%d -> %d samples  steps=%d cfg=%.1f min_area=%d  PROTO=per-class",
                 args.data, args.split, len(samples), args.uniform_sample,
                 args.shard_id, args.n_shards, len(indices),
                 args.steps, args.cfg, args.min_area)
    else:
        indices = _shard(len(samples), args.shard_id, args.n_shards,
                          args.max_samples, uniform_order=args.uniform_order,
                          seed=args.seed)
        log.info("data=%s split=%s total=%d shard=%d/%d -> %d samples  steps=%d cfg=%.1f min_area=%d  uniform_order=%s  PROTO=per-class",
                 args.data, args.split, len(samples), args.shard_id, args.n_shards,
                 len(indices), args.steps, args.cfg, args.min_area,
                 args.uniform_order)

    model = build_model(args.backend, model_path=args.model, device=args.device,
                        steps=args.steps, true_cfg_scale=args.cfg, seed=args.seed)

    t0 = time.time()
    eval_samples = evaluate(model, samples, indices, out_dir,
                            min_area=args.min_area, vis=args.vis)
    elapsed = time.time() - t0

    res = M.evaluate(eval_samples)
    res["meta"] = {
        "model": args.model, "backend": args.backend, "data": args.data,
        "split": args.split, "n_samples": len(eval_samples), "steps": args.steps,
        "cfg": args.cfg, "min_area": args.min_area, "seed": args.seed,
        "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
        "protocol": "per-class binary prompt + decode_binary_open(thr=80, e=2, d=2)",
    }

    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    _log_results(res)
    log.info("saved -> %s  (%.1fs, %.1fs/img)", out_dir / name, elapsed,
             elapsed / max(len(eval_samples), 1))


if __name__ == "__main__":
    main()
