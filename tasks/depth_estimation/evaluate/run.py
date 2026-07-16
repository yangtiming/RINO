"""Zero-shot depth estimation evaluation.

    python evaluate/run.py --model /ckpt/Qwen-Image-Edit-2511 --data <nyuv2|diode>
    python evaluate/run.py --model ... --max-samples 5 --steps 12      # quick
    python evaluate/run.py --data ... --n-shards 8 --shard-id 0        # one GPU
    python evaluate/run.py --data ... --n-shards 8 --merge             # combine

Outputs (under --output, default ./output/<model-tag>/):
    pred/<i>.npy            decoded relative-depth map (cached -> resumable)
    vis/<i>_raw.png         the model's generated grayscale image
    vis/<i>_compare.png     [input | GT | aligned-pred] strip
    results[_shardN].json   metrics + run metadata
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

# --- make the project root importable so `core` resolves -------------------
_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))
from core import available, build_model  # noqa: E402

import codec  # noqa: E402  (sibling module)
import data  # noqa: E402
import metrics as M  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("depth")

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.txt"


def _resize_to(pred: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if pred.shape == hw:
        return pred
    from scipy.ndimage import zoom

    fy, fx = hw[0] / pred.shape[0], hw[1] / pred.shape[1]
    return zoom(pred.astype(np.float32), (fy, fx), order=1)


def _shard(n: int, shard_id: int, n_shards: int, limit: int | None) -> list[int]:
    idx = list(range(n))
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _crop_mask(kind: str, hw: tuple[int, int]) -> np.ndarray:
    """Dataset-standard evaluation crop used by the official protocol."""
    h, w = hw
    m = np.zeros((h, w), bool)
    if kind == "nyuv2":                       # Eigen crop (480x640 NYUv2)
        m[45:471, 41:601] = True
    elif kind in ("kitti", "kitti_eigen"):    # Garg crop
        m[int(0.40810811 * h):int(0.99189189 * h),
          int(0.03594771 * w):int(0.96405229 * w)] = True
    else:                                      # DIODE: use its own mask, no crop
        m[:] = True
    return m


def _save_compare(path, image, pred_aligned, gt, mask):
    """Write an [input | GT | aligned-pred] plasma strip for eyeballing."""
    try:
        import matplotlib.cm as cm
    except ImportError:
        return
    h, w = gt.shape
    valid = (gt > 0) & np.isfinite(gt)
    if mask is not None:
        valid &= mask
    lo, hi = (np.percentile(gt[valid], [2, 98]) if valid.any() else (0, 1))

    def colorize(d):
        dn = np.clip((d - lo) / max(hi - lo, 1e-8), 0, 1)
        rgb = (cm.plasma(dn)[:, :, :3] * 255).astype(np.uint8)
        rgb[~np.isfinite(d)] = 128
        return rgb

    img = np.asarray(image.resize((w, h), Image.BILINEAR))
    strip = np.concatenate([img, colorize(gt), colorize(pred_aligned)], axis=1)
    Image.fromarray(strip).save(path)


def evaluate(model, samples, indices, out_dir, args):
    pred_dir, vis_dir = out_dir / "pred", out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = Path(args.prompt) if args.prompt else PROMPT_FILE
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    rows = {"raw": [], "scale": [], "affine": [], "official": []}
    dkind = data.kind(args.data)
    from tqdm.auto import tqdm

    for i in tqdm(indices, desc="depth"):
        image, gt, mask = data.load(samples[i])
        sid = samples[i]["image"].stem  # save by original image id

        cache = pred_dir / f"{sid}.npy"
        if cache.exists():
            pred = np.load(cache)
        else:
            vis = model.edit(image, prompt)
            pred = codec.decode_depth(vis.resize(image.size, Image.BILINEAR), mode=args.decode)
            np.save(cache, pred)
            if args.vis:
                vis.save(vis_dir / f"{sid}_raw.png")

        pred = _resize_to(pred, gt.shape)
        crop = _crop_mask(dkind, gt.shape)

        for mode in ("raw", "scale", "affine"):
            m = M.compute(pred, gt, mask=mask, mode=mode,
                          min_depth=args.min_depth, max_depth=args.max_depth)
            if m:
                rows[mode].append(m)
        # headline: official copied-code protocol (disparity-space + standard crop)
        mo = M.compute_official(pred, gt, mask=mask, crop=crop,
                                min_depth=args.min_depth, max_depth=args.max_depth)
        if mo:
            rows["official"].append(mo)

        if args.vis:
            a = M.compute(pred, gt, mask=mask, mode="affine",
                          min_depth=args.min_depth, max_depth=args.max_depth)
            if a:
                aligned = np.clip(pred * a["affine_a"] + a["affine_b"],
                                  args.min_depth, args.max_depth)
                _save_compare(vis_dir / f"{sid}_compare.png", image, aligned, gt, mask)

    return {k: rows[k] for k in rows}


def _summarize(per_sample: dict) -> dict:
    out = {}
    for mode, rows in per_sample.items():
        out[f"depth_{mode}"] = M.average(rows)
    return out


def _log_results(res: dict):
    for mode in ("raw", "scale", "affine", "official"):
        d = res.get(f"depth_{mode}")
        if d:
            log.info("[%-6s] δ1=%.4f δ2=%.4f δ3=%.4f  AbsRel=%.4f  RMSE=%.4f",
                     mode, d["delta1"], d["delta2"], d["delta3"],
                     d["abs_rel"], d["rmse"])


def _merge(out_dir: Path, n_shards: int):
    per = {"raw": [], "scale": [], "affine": [], "official": []}
    meta = None
    for sid in range(n_shards):
        p = out_dir / f"results_shard{sid}.json"
        if not p.exists():
            log.warning("missing %s", p.name)
            continue
        d = json.loads(p.read_text())
        meta = meta or d.get("meta")
        for mode in per:
            per[mode].extend(d["_per_sample"].get(mode, []))
    res = _summarize(per)
    if meta:
        meta["n_samples"] = max(len(v) for v in per.values())
        res["meta"] = meta
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log.info("=== merged %d shards ===", n_shards)
    _log_results(res)


def main():
    ap = argparse.ArgumentParser(description="Zero-shot depth estimation")
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511",
                    help="HF id or local checkpoint dir")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--data", help="dataset root (NYUv2 or DIODE layout)")
    ap.add_argument("--output", "-o", default=None,
                    help="output dir (default: ./output)")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=12,
                    help="diffusion steps (12 ~= 40 on depth, ~5x faster)")
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--prompt", default=None,
                    help="override prompt file (e.g. prompt_v2.txt for A/B)")
    ap.add_argument("--decode", default="luminance",
                    help="depth decode: 'luminance' (grayscale) or a colormap "
                         "name (plasma/inferno/viridis/magma) matching the prompt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-depth", type=float, default=1e-3)
    ap.add_argument("--max-depth", type=float, default=10.0,
                    help="NYUv2/DIODE-indoor=10, DIODE-outdoor=350")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    ap.add_argument("--merge", action="store_true",
                    help="combine per-shard results instead of running")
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
    per_sample = evaluate(model, samples, indices, out_dir, args)
    elapsed = time.time() - t0

    res = _summarize(per_sample)
    res["meta"] = {
        "model": args.model, "backend": args.backend, "data": args.data,
        "n_samples": len(indices), "steps": args.steps, "cfg": args.cfg,
        "seed": args.seed, "max_depth": args.max_depth,
        "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
    }
    res["_per_sample"] = per_sample

    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    _log_results(res)
    log.info("saved -> %s  (%.1fs, %.1fs/img)", out_dir / name, elapsed,
             elapsed / max(len(indices), 1))


if __name__ == "__main__":
    main()
