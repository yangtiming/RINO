"""Zero-shot 2D human-pose estimation evaluation (COCO, top-down per-person).

    python evaluate/run.py --model /ckpt/LongCat-Image-Edit --backend longcat --data $DATA_ROOT
    python evaluate/run.py --data ... --max-samples 5            # quick test
    python evaluate/run.py --data ... --n-shards 8 --shard-id 0  # one GPU
    python evaluate/run.py --data ... --n-shards 8 --merge       # combine

The editor repaints each person crop (letterboxed into a fixed 512x768 canvas)
as an OpenPose-style skeleton; `codec.decode_pose` recovers COCO-17 keypoints
color-free. We report raw PCK (absolute, directly comparable) and PA PCK
(similarity-aligned, pose structure) plus OKS. The cached canvas PNG under
`pred/` lets any decoder be re-scored offline without the GPU.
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

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))
from core import available, build_model  # noqa: E402

import codec  # noqa: E402
import data  # noqa: E402
import metrics as M  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("pose")

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.txt"
N_SAMPLES = 5          # number of pred_samples strips to keep


def _shard(n, shard_id, n_shards, limit):
    idx = list(range(n))
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _predict(model, sample, prompt, pred_dir):
    """Letterbox the crop, generate (cached), decode -> (crop, gt, bbox, pred)."""
    crop, gt, bbox, _ = data.load(sample)
    canvas, scale, ox, oy = codec.letterbox(crop, codec.CANVAS)
    cache = pred_dir / f"{sample['id']}.png"
    if cache.exists():
        gen = Image.open(cache).convert("RGB")
    else:
        gen = model.edit(canvas, prompt).resize(codec.CANVAS, Image.BILINEAR)
        gen.save(cache)
    pred = codec.unletterbox_kpts(codec.decode_pose(gen), scale, ox, oy)
    return crop, gt, bbox, pred


def evaluate(model, samples, indices, out_dir, args):
    pred_dir, vis_dir = out_dir / "pred", out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    prompt = (Path(args.prompt) if args.prompt else PROMPT_FILE).read_text(
        encoding="utf-8").strip()
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    from tqdm.auto import tqdm

    rows = []
    for n, i in enumerate(tqdm(indices, desc="pose")):
        crop, gt, bbox, pred = _predict(model, samples[i], prompt, pred_dir)
        m = M.metrics(pred, gt, bbox)
        if m:
            m["id"] = samples[i]["id"]
            rows.append(m)
        if args.vis and n < N_SAMPLES:
            w, h = crop.size
            strip = np.concatenate(
                [np.asarray(crop), codec.encode_pose(gt, (h, w)),
                 codec.encode_pose(pred, (h, w))], axis=1)
            Image.fromarray(strip).save(vis_dir / f"{samples[i]['id']}_compare.png")
    return rows


def _log_results(d):
    if not d:
        return
    log.info("raw  PCK@0.05=%.3f @0.1=%.3f @0.2=%.3f",
             d.get("pck@0.05", 0), d.get("pck@0.1", 0), d.get("pck@0.2", 0))
    log.info("PA   PCK@0.05=%.3f @0.1=%.3f @0.2=%.3f  OKS=%.3f  (n=%d)",
             d.get("pa_pck@0.05", 0), d.get("pa_pck@0.1", 0), d.get("pa_pck@0.2", 0),
             d.get("oks_mean", 0), int(d.get("n_samples", 0)))


def _samples_from_vis(out_dir):
    """Copy the first 5 compare strips to pred_samples/ (git-tracked sanity)."""
    vis_dir, dst = out_dir / "vis", out_dir / "pred_samples"
    strips = sorted(vis_dir.glob("*_compare.png"))[:N_SAMPLES]
    if not strips:
        return
    dst.mkdir(parents=True, exist_ok=True)
    for s in strips:
        (dst / s.name).write_bytes(s.read_bytes())


def _merge(out_dir, n_shards):
    rows, meta = [], None
    for sid in range(n_shards):
        p = out_dir / f"results_shard{sid}.json"
        if not p.exists():
            log.warning("missing %s", p.name)
            continue
        d = json.loads(p.read_text())
        meta = meta or d.get("meta")
        rows.extend(d.get("_per_sample", []))
    res = {"pose": M.average(rows)}
    if meta:
        meta["n_samples"] = len(rows)
        res["meta"] = meta
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    _samples_from_vis(out_dir)
    log.info("=== merged %d shards ===", n_shards)
    _log_results(res["pose"])


def main():
    ap = argparse.ArgumentParser(description="Zero-shot 2D human-pose estimation")
    ap.add_argument("--model", default="meituan-longcat/LongCat-Image-Edit")
    ap.add_argument("--backend", default="longcat", choices=available())
    ap.add_argument("--data", help="COCO root (val2017/ + annotations/)")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--prompt", default=None, help="override prompt file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    default_out = Path(__file__).resolve().parents[1] / "output"
    out_dir = Path(args.output) if args.output else (
        default_out / Path(args.model.rstrip("/")).name)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        _merge(out_dir, args.n_shards)
        return

    samples = data.discover(args.data)
    indices = _shard(len(samples), args.shard_id, args.n_shards, args.max_samples)
    log.info("data=%s total=%d shard=%d/%d -> %d samples",
             args.data, len(samples), args.shard_id, args.n_shards, len(indices))

    model = build_model(args.backend, model_path=args.model, device=args.device,
                        steps=args.steps, true_cfg_scale=args.cfg, seed=args.seed)

    t0 = time.time()
    rows = evaluate(model, samples, indices, out_dir, args)
    elapsed = time.time() - t0

    res = {"pose": M.average(rows)}
    res["meta"] = {
        "model": args.model, "backend": args.backend, "data": args.data,
        "n_samples": len(indices), "steps": args.steps, "cfg": args.cfg,
        "seed": args.seed, "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
    }
    res["_per_sample"] = rows

    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    if args.n_shards == 1:
        _samples_from_vis(out_dir)
    _log_results(res["pose"])
    log.info("saved -> %s  (%.1fs, %.1fs/img)", out_dir / name, elapsed,
             elapsed / max(len(indices), 1))


if __name__ == "__main__":
    main()
