"""Zero-shot surface-normal estimation evaluation.

    python evaluate/run.py --model /ckpt/Qwen-Image-Edit-2511 --data data/nyuv2
    python evaluate/run.py --model ... --max-samples 5 --steps 40   # quick test
    python evaluate/run.py --data ... --n-shards 8 --shard-id 0     # one GPU
    python evaluate/run.py --data ... --n-shards 8 --merge          # combine

Normals favour more diffusion steps than depth (40 >> 12) for orientation
detail. The axis convention is auto-calibrated on the first few samples and
cached to ``convention.json``.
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

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from core import available, build_model  # noqa: E402

import codec  # noqa: E402
import data  # noqa: E402
import metrics as M  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("normals")

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.txt"
N_CALIB = 5


def _shard(n, shard_id, n_shards, limit):
    idx = list(range(n))
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _resize_unit(unit: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if unit.shape[:2] == hw:
        return unit
    from scipy.ndimage import zoom

    fy, fx = hw[0] / unit.shape[0], hw[1] / unit.shape[1]
    resized = zoom(unit, (fy, fx, 1), order=1)
    out, _ = codec.to_unit(resized)
    return out


def _predict(model, sample, prompt, pred_dir, vis_dir, i, vis):
    """Return (pred_unit_at_gt_res, gt_unit, valid_mask) for one sample."""
    image, gt_raw, gt_mask = data.load(sample)
    sid = sample["image"].stem  # save by original image id
    gt_unit, gt_valid = codec.to_unit(gt_raw)
    hw = gt_unit.shape[:2]

    cache = pred_dir / f"{sid}.npy"
    if cache.exists():
        pred_unit = np.load(cache)
    else:
        gen = model.edit(image, prompt)
        pred_unit = codec.decode_normals(gen.resize(image.size, Image.BILINEAR))
        np.save(cache, pred_unit)
        if vis:
            gen.save(vis_dir / f"{sid}_raw.png")

    pred_unit = _resize_unit(pred_unit, hw)
    valid = gt_valid
    if gt_mask is not None:
        valid = valid & gt_mask
    return image, pred_unit, gt_unit, valid


def evaluate(model, samples, indices, out_dir, args):
    pred_dir, vis_dir = out_dir / "pred", out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = Path(args.prompt) if args.prompt else PROMPT_FILE
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    from tqdm.auto import tqdm

    # --- pass 1: calibrate the axis convention (cached) ---------------------
    conv_path = out_dir / "convention.json"
    if conv_path.exists():
        c = json.loads(conv_path.read_text())
        perm, signs = tuple(c["perm"]), tuple(c["signs"])
        log.info("loaded convention perm=%s signs=%s (%.2f deg)", perm, signs, c["mean"])
    else:
        triples = []
        for i in tqdm(indices[:N_CALIB], desc="calibrate"):
            _, pu, gu, valid = _predict(model, samples[i], prompt, pred_dir,
                                        vis_dir, i, args.vis)
            triples.append((pu, gu, valid))
        perm, signs, mean = M.calibrate(triples)
        log.info("calibrated perm=%s signs=%s (mean=%.2f deg)", perm, signs, mean)
        conv_path.write_text(json.dumps(
            {"perm": list(perm), "signs": list(signs), "mean": mean}))

    # --- pass 2: score every sample under the chosen convention -------------
    rows = []
    for i in tqdm(indices, desc="normals"):
        image, pu, gu, valid = _predict(model, samples[i], prompt, pred_dir,
                                        vis_dir, i, args.vis)
        m = M.metrics(pu, gu, valid, perm, signs)
        if m:
            rows.append(m)
        if args.vis:
            sid = samples[i]["image"].stem
            calib = M.apply_convention(pu, perm, signs)
            h, w = gu.shape[:2]
            img = np.asarray(image.resize((w, h), Image.BILINEAR))
            strip = np.concatenate(
                [img, codec.encode_normals(gu), codec.encode_normals(calib)], axis=1)
            Image.fromarray(strip).save(vis_dir / f"{sid}_compare.png")

    return rows, (perm, signs)


def _log_results(d):
    if not d:
        return
    log.info("Mean=%.2f deg  Median=%.2f deg  RMSE=%.2f deg",
             d["mean"], d["median"], d["rmse"])
    log.info("<11.25=%.4f  <22.5=%.4f  <30=%.4f",
             d["acc_11.25"], d["acc_22.5"], d["acc_30"])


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
    res = {"normals": M.average(rows)}
    conv = out_dir / "convention.json"
    if conv.exists():
        c = json.loads(conv.read_text())
        res["normals"].update(axis_perm=c["perm"], axis_signs=c["signs"])
    if meta:
        meta["n_samples"] = len(rows)
        res["meta"] = meta
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log.info("=== merged %d shards ===", n_shards)
    _log_results(res["normals"])


def main():
    ap = argparse.ArgumentParser(description="Zero-shot surface-normal estimation")
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--data", help="NYUv2 root (images/ + normals/)")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=40,
                    help="normals need more steps than depth")
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--prompt", default=None,
                    help="override prompt file (e.g. prompt_v2.txt for A/B)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    default_out = Path(__file__).resolve().parents[1] / "output"
    # --output is the exact run dir (launch.sh sets output/<backend>_full_<split>);
    # only the bare default nests the model name so ad-hoc calls don't collide.
    out_dir = Path(args.output) if args.output else (default_out / Path(args.model.rstrip("/")).name)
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
    rows, (perm, signs) = evaluate(model, samples, indices, out_dir, args)
    elapsed = time.time() - t0

    res = {"normals": M.average(rows)}
    res["normals"].update(axis_perm=list(perm), axis_signs=list(signs))
    res["meta"] = {
        "model": args.model, "backend": args.backend, "data": args.data,
        "n_samples": len(indices), "steps": args.steps, "cfg": args.cfg,
        "seed": args.seed, "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
    }
    res["_per_sample"] = rows

    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    _log_results(res["normals"])
    log.info("saved -> %s  (%.1fs, %.1fs/img)", out_dir / name, elapsed,
             elapsed / max(len(indices), 1))


if __name__ == "__main__":
    main()
