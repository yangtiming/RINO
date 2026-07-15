"""Zero-shot referring expression comprehension + segmentation (RefCOCO).

Protocol: feed the editor the source image plus a prompt that names the
referring expression and asks for a pure-white silhouette of that single
object over a pure-black background. Threshold + largest-CC decode the
returned RGB into a binary mask; take its tight axis-aligned bbox.

One generation per (image, expression) pair yields two parallel blocks:
    REC bbox Acc@0.5 / Acc@0.7 / mean IoU
    RES mask oIoU / mIoU       / Acc@0.5

Usage:
    python evaluate/run.py --model /ckpt/Qwen-Image-Edit-2511 \\
        --data /datasets/refcoco_root --dataset refcoco --split val
    python evaluate/run.py --model ... --max-samples 5             # smoke
    python evaluate/run.py --data ... --n-shards 8 --shard-id 0    # one GPU

Outputs (under --output, default ./output/<model-tag>_referring_expression/):
    pred/<i>.png            generated binary silhouette (cached, resumable)
    pred/<i>_prompt.txt     prompt used for this expression
    vis/<i>_compare.png     [input | GT box+mask | pred box+mask | gen] strip
    results[_shardN].json   REC + RES metrics, plus meta block
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from core import available, build_model  # noqa: E402

import codec  # noqa: E402
import data  # noqa: E402
import metrics as M  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("refexp")


def _shard(n, shard_id, n_shards, limit):
    idx = list(range(n))
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _draw_box(img: Image.Image, box, colour, label: str = "", width: int = 3) -> Image.Image:
    out = img.copy()
    drw = ImageDraw.Draw(out)
    if box is not None:
        x0, y0, x1, y1 = box
        drw.rectangle([x0, y0, x1, y1], outline=colour, width=width)
        if label:
            drw.text((x0 + 2, max(0, y0 - 11)), label, fill=colour)
    return out


def _overlay_mask(img: Image.Image, mask: np.ndarray | None, colour) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).copy()
    if mask is not None and mask.any():
        col = np.array(colour, dtype=np.float32)
        sel = mask
        arr[sel] = (0.5 * arr[sel].astype(np.float32) + 0.5 * col).astype(np.uint8)
    return Image.fromarray(arr)


def evaluate(model, samples, indices, out_dir, *, min_area, v_thr, vis,
             prompt_template=None, decoder="binary", diff_thr=40):
    pred_dir = out_dir / "pred"
    vis_dir = out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    from tqdm.auto import tqdm

    records = []
    prompt_logged = False
    for i in tqdm(indices, desc="refexp"):
        sample = samples[i]
        image, (h, w), gt_mask, gt_box, expr = data.load(sample)

        prompt = codec.build_prompt(expr, template=prompt_template)
        (pred_dir / f"{i:06d}_prompt.txt").write_text(prompt, encoding="utf-8")
        if not prompt_logged:
            (out_dir / "prompt_example.txt").write_text(prompt, encoding="utf-8")
            prompt_logged = True

        cache_img = pred_dir / f"{i:06d}.png"
        if cache_img.exists():
            gen = Image.open(cache_img).convert("RGB")
        else:
            gen = model.edit(image, prompt)
            gen.save(cache_img)

        if decoder == "diff":
            out = codec.decode_diff(image, gen, (h, w),
                                    thr_l1=diff_thr, min_area=min_area)
        else:
            out = codec.decode(gen, (h, w), v_thr=v_thr, min_area=min_area)
        if out is None:
            pred_mask, pred_box = None, None
        else:
            pred_mask, pred_box, _ = out

        if vis:
            gt_img = _draw_box(_overlay_mask(image, gt_mask, (0, 255, 0)), gt_box,
                               (0, 255, 0), "GT")
            pred_img = _draw_box(_overlay_mask(image, pred_mask, (255, 64, 64)),
                                 pred_box, (255, 64, 64), "PRED")
            strip = np.concatenate([
                np.asarray(image),
                np.asarray(gt_img),
                np.asarray(pred_img),
                np.asarray(gen.resize((w, h), Image.NEAREST)),
            ], axis=1)
            Image.fromarray(strip).save(vis_dir / f"{i:06d}_compare.png")

        records.append({
            "gt_box": gt_box,
            "gt_mask": gt_mask,
            "pred_box": pred_box,
            "pred_mask": pred_mask,
        })
    return records


def _log_results(d):
    rec, res = d["rec"], d["res"]
    log.info(
        "REC  Acc@0.5=%.4f  Acc@0.7=%.4f  meanIoU=%.4f  (n=%d, missed=%d)",
        rec["acc@0.5"], rec["acc@0.7"], rec["mean_iou"], rec["n"], rec["n_missed"],
    )
    log.info(
        "RES  oIoU=%.4f  mIoU=%.4f  Acc@0.5=%.4f  (n=%d, missed=%d)",
        res["oiou"], res["miou"], res["acc@0.5"], res["n"], res["n_missed"],
    )


def main():
    ap = argparse.ArgumentParser(
        description="Zero-shot referring-expression comprehension + segmentation (RefCOCO).")
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--data", required=True,
                    help="jxu124/refcocog root containing data/*.parquet")
    ap.add_argument("--images-dir", required=True,
                    help="dir holding COCO_train2014_*.jpg files (no subfolders)")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"],
                    help="UMD split to evaluate")
    ap.add_argument("--expressions", default="all", choices=["all", "first"],
                    help="evaluate per-expression (default) or only the first per ref")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--min-area", type=int, default=50)
    ap.add_argument("--v-thr", type=int, default=128,
                    help="max(R,G,B) threshold separating white silhouette from black bg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    ap.add_argument("--prompt-file", default=None,
                    help="override prompt.txt; file must contain '{expression}'")
    ap.add_argument("--decoder", default="binary", choices=["binary", "diff"],
                    help="binary: white-on-black silhouette; diff: edit-vs-source L1 diff")
    ap.add_argument("--diff-thr", type=int, default=40,
                    help="L1 RGB threshold for --decoder diff")
    args = ap.parse_args()
    prompt_template = (
        Path(args.prompt_file).read_text(encoding="utf-8").strip()
        if args.prompt_file else None
    )

    default_out = Path(__file__).resolve().parents[1] / "output"
    data_tag = Path(args.data.rstrip("/")).name
    tag = f"{Path(args.model.rstrip('/')).name}_referring_expression_{data_tag}_{args.split}"
    out_dir = (Path(args.output) if args.output else default_out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = data.discover(
        args.data, split=args.split, images_dir=args.images_dir,
        expressions=args.expressions,
    )
    indices = _shard(len(samples), args.shard_id, args.n_shards, args.max_samples)
    log.info("data=%s split=%s total=%d shard=%d/%d -> %d expressions  steps=%d cfg=%.1f",
             args.data, args.split, len(samples), args.shard_id,
             args.n_shards, len(indices), args.steps, args.cfg)

    model = build_model(args.backend, model_path=args.model, device=args.device,
                        steps=args.steps, true_cfg_scale=args.cfg, seed=args.seed)

    t0 = time.time()
    records = evaluate(model, samples, indices, out_dir,
                       min_area=args.min_area, v_thr=args.v_thr, vis=args.vis,
                       prompt_template=prompt_template, decoder=args.decoder,
                       diff_thr=args.diff_thr)
    elapsed = time.time() - t0

    res = M.evaluate(records)
    res["meta"] = {
        "model": args.model, "backend": args.backend, "data": args.data,
        "images_dir": args.images_dir,
        "split": args.split, "expressions": args.expressions,
        "n_samples": len(records), "steps": args.steps, "cfg": args.cfg,
        "min_area": args.min_area, "v_thr": args.v_thr,
        "decoder": args.decoder, "diff_thr": args.diff_thr, "seed": args.seed,
        "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
        "protocol": "single-object white-silhouette prompt + binary threshold + largest CC",
    }

    name = (f"results_shard{args.shard_id}.json"
            if args.n_shards > 1 else "results.json")
    (out_dir / name).write_text(json.dumps(res, indent=2))
    _log_results(res)
    log.info("saved -> %s  (%.1fs, %.2fs/expr)", out_dir / name, elapsed,
             elapsed / max(len(records), 1))


if __name__ == "__main__":
    main()
