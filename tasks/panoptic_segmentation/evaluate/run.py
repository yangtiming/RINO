"""Zero-shot panoptic segmentation evaluation (Cityscapes / ADE20K / COCO).

    python evaluate/run.py --model Qwen/Qwen-Image-Edit-2511 --data <root>
    python evaluate/run.py --data <root> --dataset coco --max-samples 5   # quick test
    python evaluate/run.py --data <root> --n-shards 8 --shard-id 0         # one GPU
    python evaluate/run.py --data <root> --n-shards 8 --merge              # combine

Single-pass: one ``(image, prompt) -> image`` editor call paints each present
class a flat colour. The colour map is decoded to a class map and turned into
panoptic segments (stuff = one segment/class; things = connected components).
Scored with PQ. The dataset is auto-detected from ``--data`` unless ``--dataset``
is given. Only classes present in the GT are named in the prompt (oracle list).

Outputs (under --output, default ./output/<backend>_full_<dataset>/):
    pred/<i>.npy            decoded panoptic enc map (cached -> resumable)
    vis/<i>_raw.png         the model's generated colour map
    vis/<i>_compare.png     [input | GT | pred] panoptic-colour strip
    results[_shardN].json   global PQ / SQ / RQ (+ things/stuff + per-class)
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
_ROOT = _HERE.parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))
from core import available, build_model  # noqa: E402

import codec  # noqa: E402
import data  # noqa: E402
import metrics as M  # noqa: E402
import palette as P  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("panoptic")

_ENC_DIV = 1000


def _shard(n, shard_id, n_shards, limit):
    idx = list(range(n))
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _colourize(pal, enc: np.ndarray) -> np.ndarray:
    """Panoptic enc map -> RGB: class colour, darkened per-instance to separate."""
    h, w = enc.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for v in np.unique(enc):
        if v <= 0:
            continue
        train_id, idx = int(v) // _ENC_DIV - 1, int(v) % _ENC_DIV
        base = np.array(pal.vis_colours[train_id], dtype=np.float32)
        shade = 1.0 - 0.18 * (idx % 3)
        out[enc == v] = np.clip(base * shade, 0, 255).astype(np.uint8)
    return out


def _decode_one(model, pal, image, assigned, prompt, vis_dir, i):
    """One editor pass -> decode to a panoptic enc map."""
    w0, h0 = image.size
    gen = model.edit(image, prompt)
    seg_map = codec.decode_semantic(gen, (h0, w0), assigned)
    enc = codec.panoptic_from_semantic(pal, seg_map)
    if vis_dir is not None:
        gen.save(vis_dir / f"{i:05d}_raw.png")
    return enc


def evaluate(model, pal, entries, indices, out_dir, args):
    pred_dir, vis_dir = out_dir / "pred", out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    from tqdm.auto import tqdm

    n_classes = len(pal.classes)
    rows = []
    prompt_logged = False
    for i in tqdm(indices, desc=f"panoptic/{pal.name}"):
        image, gt = data.load(pal, entries[i])
        present = codec.present_classes(gt)
        if not present:
            continue
        assigned = pal.assign(present)
        prompt = codec.build_prompt(pal, assigned)
        if not prompt_logged:
            (out_dir / "prompt_example.txt").write_text(prompt, encoding="utf-8")
            prompt_logged = True

        cache = pred_dir / f"{i:05d}.npy"
        if cache.exists():
            pred = np.load(cache)
        else:
            pred = _decode_one(model, pal, image, assigned, prompt,
                               vis_dir if args.vis else None, i)
            np.save(cache, pred)
            if args.vis:
                h, w = gt.shape
                strip = np.concatenate(
                    [np.asarray(image.resize((w, h), Image.BILINEAR)),
                     _colourize(pal, gt), _colourize(pal, pred)], axis=1)
                Image.fromarray(strip).save(vis_dir / f"{i:05d}_compare.png")

        rows.append(M.pq_counts(pred, gt, n_classes))
    return rows


def _log_results(d):
    if d:
        log.info("PQ=%.4f  SQ=%.4f  RQ=%.4f  |  PQ_th=%.4f  PQ_st=%.4f  (%d classes)",
                 d["pq"], d["sq"], d["rq"], d["pq_things"], d["pq_stuff"],
                 d["n_classes_with_support"])


def _merge(pal, out_dir, n_shards):
    rows, meta = [], None
    for sid in range(n_shards):
        p = out_dir / f"results_shard{sid}.json"
        if not p.exists():
            log.warning("missing %s", p.name)
            continue
        d = json.loads(p.read_text())
        meta = meta or d.get("meta")
        rows.extend(d.get("_per_sample", []))
    res = {"panoptic": M.aggregate(rows, pal)}
    if meta:
        meta["n_samples"] = len(rows)
        res["meta"] = meta
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log.info("=== merged %d shards (%d samples) ===", n_shards, len(rows))
    _log_results(res["panoptic"])


def main():
    ap = argparse.ArgumentParser(description="Zero-shot panoptic segmentation "
                                             "(single-pass)")
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--data", help="dataset root (auto-detected family)")
    ap.add_argument("--dataset", choices=P.DATASETS, default=None,
                    help="override dataset auto-detection")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-offload", dest="offload", action="store_false",
                    help="keep the whole pipeline on GPU (needs ~58GB VRAM, "
                         "much faster than the default CPU offload)")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    dataset = args.dataset or data.detect(args.data)
    pal = P.load(dataset)

    default_out = _HERE.parents[0] / "output" / f"{args.backend}_full_{dataset}"
    out_dir = Path(args.output) if args.output else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        _merge(pal, out_dir, args.n_shards)
        return

    entries = data.discover(pal, args.data)
    indices = _shard(len(entries), args.shard_id, args.n_shards, args.max_samples)
    log.info("dataset=%s data=%s total=%d shard=%d/%d -> %d samples  (single-pass)",
             dataset, args.data, len(entries), args.shard_id, args.n_shards,
             len(indices))

    build_kw = dict(model_path=args.model, device=args.device, steps=args.steps,
                    true_cfg_scale=args.cfg, seed=args.seed)
    if args.backend == "qwen":
        build_kw["offload"] = args.offload
    model = build_model(args.backend, **build_kw)

    t0 = time.time()
    rows = evaluate(model, pal, entries, indices, out_dir, args)
    elapsed = time.time() - t0

    res = {"panoptic": M.aggregate(rows, pal)}
    res["meta"] = {
        "model": args.model, "backend": args.backend, "data": args.data,
        "dataset": dataset, "n_samples": len(indices), "steps": args.steps,
        "cfg": args.cfg, "seed": args.seed, "method": "single-pass",
        "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
    }
    res["_per_sample"] = rows

    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    _log_results(res["panoptic"])
    log.info("saved -> %s  (%.1fs, %.1fs/img)", out_dir / name, elapsed,
             elapsed / max(len(indices), 1))


if __name__ == "__main__":
    main()
