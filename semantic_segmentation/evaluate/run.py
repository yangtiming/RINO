"""Zero-shot semantic segmentation evaluation (Cityscapes / PASCAL VOC).

    python evaluate/run.py --model /ckpt/Qwen-Image-Edit-2511 --data data/Cityscapes
    python evaluate/run.py --dataset ade20k --data data/ADE20K --steps 12 --cfg 5.0 --refine
    python evaluate/run.py --model ... --max-samples 50 --steps 12   # quick bench
    python evaluate/run.py --model ... --max-samples 50 --steps 40   # vs 12-step
    bash bench_50.sh                                                 # run both + compare
    python evaluate/run.py --data ... --n-shards 8 --shard-id 0    # one GPU
    python evaluate/run.py --data ... --n-shards 8 --merge         # combine

Outputs (under --output, default ./output/<model-tag>/):
    pred/<i>.npy            decoded train-id map (cached -> resumable)
    vis/<i>_raw.png         the model's generated colour map
    vis/<i>_compare.png     [input | GT | pred] official-palette strip
    results[_shardN].json   global mIoU / pixel-acc / per-class IoU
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

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_EVAL))

_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_pre.add_argument("--dataset", default="cityscapes", choices=["cityscapes", "voc", "ade20k"])
_dataset, _ = _pre.parse_known_args()
import dataset as D  # noqa: E402
D.configure(_dataset.dataset)

from core import available, build_model  # noqa: E402

import codec  # noqa: E402
import codec7  # noqa: E402
import data  # noqa: E402
import ensemble as E  # noqa: E402
import hierarchical as H  # noqa: E402
import metrics as M  # noqa: E402
import refine as R  # noqa: E402
from palette import PALETTE_TAG, TRAINID_TO_SUPERCAT, VIS_COLOURS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("seg")


def _shard(n, shard_id, n_shards, limit):
    idx = list(range(n))
    if limit:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def _resolve_all_indices(n_pairs: int, args) -> list[int]:
    """Fixed subset for fair prompt comparison."""
    if args.subset_file:
        data = json.loads(Path(args.subset_file).read_text(encoding="utf-8"))
        return list(data["indices"])
    if args.subset_seed is not None:
        import random
        k = args.max_samples or n_pairs
        rng = random.Random(args.subset_seed)
        return sorted(rng.sample(range(n_pairs), min(k, n_pairs)))
    idx = list(range(n_pairs))
    if args.max_samples:
        return idx[: args.max_samples]
    return idx


def _shard_indices(all_indices: list[int], shard_id: int, n_shards: int) -> list[int]:
    return all_indices[shard_id::n_shards]


def _parse_ensemble_seeds(spec: str) -> list[int]:
    return [int(s.strip()) for s in spec.split(",") if s.strip()]


def _resolve_out_dir(args, default_out: Path) -> Path:
    """Separate runs by steps (and optional sample cap) so pred caches never collide."""
    base = Path(args.output) if args.output else default_out
    if args.output:
        return base
    tag = Path(args.model.rstrip("/")).name
    if D.current() in ("voc", "ade20k"):
        tag = f"{tag}_{D.current()}"
    if args.max_samples is not None:
        tag = f"{tag}_n{args.max_samples}"
    tag = f"{tag}_steps{args.steps}"
    if PALETTE_TAG != "palv1":
        tag = f"{tag}_{PALETTE_TAG}"
    mode = getattr(args, "decode_mode", "rgb")
    if mode == "lab":
        tag = f"{tag}_lab"
    elif mode == "lab_adapt":
        tag = f"{tag}_lab_adapt"
    if getattr(args, "hierarchical", False):
        n = 10 if D.current() == "ade20k" else 7
        tag = f"{tag}_hier{n}"
        if getattr(args, "hier_fine", "single") == "per_cat":
            tag = f"{tag}_pcf"
    if getattr(args, "ensemble", False):
        n = len(_parse_ensemble_seeds(args.ensemble_seeds))
        if args.refine or getattr(args, "ensemble_refine", False):
            tag = f"{tag}_refined_ens{n}"
        else:
            tag = f"{tag}_ens{n}"
    elif getattr(args, "refine", False) or getattr(args, "refine_only", False):
        tag = f"{tag}_refined"
    if getattr(args, "prompt_tag", None):
        tag = f"{tag}_{args.prompt_tag}"
    if getattr(args, "sweep_tag", None):
        tag = f"{tag}_{args.sweep_tag}"
    elif args.cfg != 4.0 and not args.output:
        tag = f"{tag}_cfg{args.cfg:g}".replace(".", "p")
    return base / tag


def _seed_pred_dir(out_dir: Path, seed: int, args) -> Path:
    src = getattr(args, "ensemble_seed0_source", None)
    if seed == 0 and src:
        return Path(src) / "pred"
    return out_dir / f"seed{seed}" / "pred"


def _raw_source_dir(args, out_dir: Path) -> Path:
    if args.raw_source:
        return Path(args.raw_source)
    # decode-only: read raw/ from the rgb baseline sibling (same steps, no decode suffix).
    name = out_dir.name
    for suffix in ("_lab_adapt", "_lab", "_refined"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return out_dir.parent / name


def _pred_source_dir(args, out_dir: Path) -> Path:
    if args.pred_source:
        return Path(args.pred_source)
    if args.refine_only and out_dir.name.endswith("_refined"):
        return out_dir.parent / out_dir.name.removesuffix("_refined")
    return out_dir


def _colourize(train_map: np.ndarray) -> np.ndarray:
    h, w = train_map.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c, colour in enumerate(VIS_COLOURS):
        out[train_map == c] = colour
    return out


def _apply_refine(pred, args):
    if not (args.refine or args.refine_only):
        return pred
    return R.refine(
        pred,
        window=args.refine_window,
        min_area=args.refine_min_area,
        mode=not args.refine_no_mode,
        blobs=not args.refine_no_blobs,
    )


def evaluate(model, pairs, indices, out_dir, vis, args, *, use_cache=True):
    pred_dir = out_dir / "pred"
    vis_dir = out_dir / "vis"
    raw_dir = out_dir / "raw"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if args.save_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    src_dir = _pred_source_dir(args, out_dir) / "pred" if args.refine_only else pred_dir
    raw_src = _raw_source_dir(args, out_dir) / "raw"
    from tqdm.auto import tqdm

    rows = []
    prompt_logged = False
    for i in tqdm(indices, desc="decode" if args.decode_only else ("refine" if args.refine_only else "seg")):
        image, gt = data.load(pairs[i])
        h, w = gt.shape
        present = codec.present_classes(gt)
        if not present:
            continue
        prompt = codec.build_prompt(present)
        if not prompt_logged:
            (out_dir / "prompt_example.txt").write_text(prompt, encoding="utf-8")
            prompt_logged = True

        cache = pred_dir / f"{i:04d}.npy"
        if args.decode_only:
            raw_path = raw_src / f"{i:04d}.png"
            if not raw_path.exists():
                log.warning("missing %s", raw_path.name)
                continue
            gen = Image.open(raw_path)
            pred = codec.decode(gen, (h, w), present, decode_mode=args.decode_mode)
            np.save(cache, pred)
        elif args.refine_only:
            src = src_dir / f"{i:04d}.npy"
            if not src.exists():
                log.warning("missing %s", src.name)
                continue
            pred = _apply_refine(np.load(src), args)
            np.save(cache, pred)
        elif use_cache and cache.exists() and not args.save_raw:
            pred = np.load(cache)
            if args.refine:
                pred = _apply_refine(pred, args)
                np.save(cache, pred)
        else:
            raw_path = raw_dir / f"{i:04d}.png"
            if args.save_raw and raw_path.exists() and use_cache:
                gen = Image.open(raw_path)
            else:
                gen = model.edit(image, prompt)
                if args.save_raw:
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    gen.save(raw_path)
            pred = codec.decode(gen, (h, w), present, decode_mode=args.decode_mode)
            pred = _apply_refine(pred, args)
            np.save(cache, pred)
            if vis:
                gen.save(vis_dir / f"{i:04d}_raw.png")
                strip = np.concatenate(
                    [np.asarray(image.resize((w, h), Image.BILINEAR)),
                     _colourize(gt), _colourize(pred)], axis=1)
                Image.fromarray(strip).save(vis_dir / f"{i:04d}_compare.png")

        c = M.counts(pred, gt)
        if c:
            rows.append(c)
    return rows


def _coarse_codec():
    if D.current() == "ade20k":
        import codec_ade10 as cc  # noqa: E402
        return cc
    import codec7 as cc  # noqa: E402
    return cc


def _supercat_info():
    cc = _coarse_codec()
    if D.current() == "ade20k":
        names = [cc.CAT10_GROUP_NAMES[i] for i in range(cc.N_SUPER)]
        return cc.N_SUPER, names
    names = [cc.CAT7_GROUP_NAMES[i] for i in range(len(cc.CAT7_NAMES))]
    return len(names), names


def _attach_coarse_counts(row: dict, pred, pred_coarse, gt) -> None:
    if pred_coarse is None or D.current() not in ("ade20k", "cityscapes"):
        return
    n_super, _ = _supercat_info()
    cc = M.counts_coarse_pass(pred_coarse, gt, TRAINID_TO_SUPERCAT, n_super)
    cf = M.counts_coarse_from_fine(pred, gt, TRAINID_TO_SUPERCAT, n_super)
    if cc:
        row["_coarse_pass"] = cc
    if cf:
        row["_coarse_from_fine"] = cf


def _aggregate_hier_extras(rows: list[dict], key: str) -> dict | None:
    extra = [r[key] for r in rows if key in r]
    if not extra:
        return None
    n_super, names = _supercat_info()
    return M.aggregate_supercat(extra, n_super, names)


def _build_result_dict(rows: list[dict], meta: dict | None) -> dict:
    res = {"segmentation": M.aggregate(rows)}
    coarse_pass = _aggregate_hier_extras(rows, "_coarse_pass")
    coarse_ff = _aggregate_hier_extras(rows, "_coarse_from_fine")
    if coarse_pass:
        res["coarse_segmentation"] = coarse_pass
    if coarse_ff:
        res["coarse_from_fine"] = coarse_ff
    if meta:
        res["meta"] = meta
    res["_per_sample"] = rows
    return res


def evaluate_hierarchical(model, pairs, indices, out_dir, vis, args, *, use_cache=True):
    codec_coarse = _coarse_codec()
    per_cat = getattr(args, "hier_fine", "single") == "per_cat"
    pred_dir = out_dir / "pred"
    pred7_dir = out_dir / "pred_coarse"
    pred_fine_cat_dir = out_dir / "pred_fine_by_cat"
    vis_dir = out_dir / "vis"
    raw7_dir = out_dir / "raw_coarse"
    raw19_dir = out_dir / "raw_fine"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred7_dir.mkdir(parents=True, exist_ok=True)
    if per_cat:
        pred_fine_cat_dir.mkdir(parents=True, exist_ok=True)
    if vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if args.save_raw:
        raw7_dir.mkdir(parents=True, exist_ok=True)
        if not per_cat:
            raw19_dir.mkdir(parents=True, exist_ok=True)

    from tqdm.auto import tqdm

    rows = []
    logged = False
    for i in tqdm(indices, desc="hier2" if per_cat else "hier"):
        image, gt = data.load(pairs[i])
        h, w = gt.shape
        present = codec.present_classes(gt)
        present_cats = codec_coarse.present_cats(gt)
        if not present or not present_cats:
            continue

        by_cat: dict[int, list[int]] = {}
        for tid in present:
            by_cat.setdefault(int(TRAINID_TO_SUPERCAT[tid]), []).append(tid)
        for cat in by_cat:
            by_cat[cat] = sorted(by_cat[cat])

        prompt_coarse = codec_coarse.build_prompt(present_cats)
        if not logged:
            (out_dir / "prompt_coarse_example.txt").write_text(prompt_coarse, encoding="utf-8")
            if per_cat:
                example = by_cat[present_cats[0]][:3]
                (out_dir / "prompt_fine_per_cat_example.txt").write_text(
                    codec.build_prompt(example), encoding="utf-8")
            else:
                (out_dir / "prompt_fine_example.txt").write_text(
                    codec.build_prompt(present), encoding="utf-8")
            logged = True

        cache = pred_dir / f"{i:04d}.npy"
        cache7 = pred7_dir / f"{i:04d}.npy"
        pred7 = None
        if use_cache and cache.exists():
            pred = np.load(cache)
            if cache7.exists():
                pred7 = np.load(cache7)
        else:
            if use_cache and cache7.exists():
                pred7 = np.load(cache7)
            else:
                gen7 = model.edit(image, prompt_coarse)
                pred7 = codec_coarse.decode(gen7, (h, w), present_cats)
                np.save(cache7, pred7)
                if args.save_raw:
                    gen7.save(raw7_dir / f"{i:04d}.png")

            if per_cat:
                fine_by_cat: dict[int, np.ndarray] = {}
                for cat in present_cats:
                    present_in_cat = by_cat.get(cat, [])
                    if not present_in_cat:
                        continue
                    cache_fine = pred_fine_cat_dir / f"{i:04d}_cat{cat}.npy"
                    if use_cache and cache_fine.exists():
                        fine_by_cat[cat] = np.load(cache_fine)
                        continue
                    prompt = codec.build_prompt(present_in_cat)
                    gen = model.edit(image, prompt)
                    pred_fine = codec.decode(
                        gen, (h, w), present_in_cat, decode_mode=args.decode_mode)
                    np.save(cache_fine, pred_fine)
                    fine_by_cat[cat] = pred_fine
                pred = H.fuse_per_cat(pred7, fine_by_cat)
            else:
                raw19_path = raw19_dir / f"{i:04d}.png"
                if use_cache and raw19_path.exists():
                    gen19 = Image.open(raw19_path)
                else:
                    gen19 = model.edit(image, codec.build_prompt(present))
                    if args.save_raw:
                        raw19_dir.mkdir(parents=True, exist_ok=True)
                        gen19.save(raw19_path)
                pred = H.fuse(pred7, gen19, (h, w), present)

            if args.refine:
                unref_dir = out_dir / "pred_unrefined"
                unref_dir.mkdir(parents=True, exist_ok=True)
                np.save(unref_dir / f"{i:04d}.npy", pred)
            pred = _apply_refine(pred, args)
            np.save(cache, pred)
            if vis:
                strip = np.concatenate(
                    [np.asarray(image.resize((w, h), Image.BILINEAR)),
                     _colourize(gt), _colourize(pred)], axis=1)
                Image.fromarray(strip).save(vis_dir / f"{i:04d}_compare.png")

        c = M.counts(pred, gt)
        if c:
            _attach_coarse_counts(c, pred, pred7, gt)
            rows.append(c)
    return rows


def evaluate_ensemble(model, pairs, indices, out_dir, vis, args, *, use_cache=True):
    seeds = _parse_ensemble_seeds(args.ensemble_seeds)
    pred_dir = out_dir / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)

    from tqdm.auto import tqdm

    rows = []
    prompt_logged = False
    for i in tqdm(indices, desc=f"ens{len(seeds)}"):
        image, gt = data.load(pairs[i])
        h, w = gt.shape
        present = codec.present_classes(gt)
        if not present:
            continue
        prompt = codec.build_prompt(present)
        if not prompt_logged:
            (out_dir / "prompt_example.txt").write_text(prompt, encoding="utf-8")
            prompt_logged = True

        per_seed = []
        for seed in seeds:
            seed_dir = _seed_pred_dir(out_dir, seed, args)
            cache = seed_dir / f"{i:04d}.npy"
            readonly = seed == 0 and bool(args.ensemble_seed0_source)
            if use_cache and cache.exists():
                per_seed.append(np.load(cache))
                continue
            if model is None:
                log.warning("missing %s for seed %d", cache.name, seed)
                break
            gen = model.edit(image, prompt, seed=seed)
            pred = codec.decode(gen, (h, w), present, decode_mode=args.decode_mode)
            if args.refine:
                pred = _apply_refine(pred, args)
            if not readonly:
                seed_dir.mkdir(parents=True, exist_ok=True)
                np.save(cache, pred)
            per_seed.append(pred)

        if len(per_seed) != len(seeds):
            continue
        fused = E.majority_vote(per_seed)
        np.save(pred_dir / f"{i:04d}.npy", fused)

        c = M.counts(fused, gt)
        if c:
            rows.append(c)
    return rows


def _log_results(d, label="150-cls"):
    if d:
        log.info("%s mIoU=%.4f  PixelAcc=%.4f  (%d classes with support)",
                 label, d["miou"], d["pixel_accuracy"], d["n_classes_with_support"])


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
    if meta:
        meta["n_samples"] = len(rows)
    res = _build_result_dict(rows, meta)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log.info("=== merged %d shards ===", n_shards)
    _log_results(res["segmentation"], "fine")
    if "coarse_segmentation" in res:
        _log_results(res["coarse_segmentation"], "coarse pass")
    if "coarse_from_fine" in res:
        _log_results(res["coarse_from_fine"], "coarse from fine")


def main():
    ap = argparse.ArgumentParser(description="Zero-shot semantic segmentation", allow_abbrev=False)
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--dataset", default="cityscapes", choices=["cityscapes", "voc", "ade20k"])
    ap.add_argument("--data", help="Dataset root (Cityscapes or VOCdevkit)")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--subset-file", default=None,
                    help="JSON with fixed image indices (same subset across runs)")
    ap.add_argument("--subset-seed", type=int, default=None,
                    help="Random seed for --max-samples subset (deterministic)")
    ap.add_argument("--prompt-file", default=None,
                    help="Prompt template with {class_color_list} placeholder")
    ap.add_argument("--prompt-tag", default=None,
                    help="Short name appended to output dir (e.g. p1_flat_mask)")
    ap.add_argument("--sweep-tag", default=None,
                    help="Generic sweep label appended to output dir (e.g. cfg5p0)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--no-vis", dest="vis", action="store_false")
    ap.add_argument("--no-cache", dest="use_cache", action="store_false",
                    help="re-run inference even if pred/<i>.npy exists")
    ap.add_argument("--decode-mode", default="rgb", choices=["rgb", "lab", "lab_adapt"],
                    help="nearest-colour decode metric (default: rgb)")
    ap.add_argument("--save-raw", action="store_true",
                    help="always cache model output to raw/<i>.png for re-decode")
    ap.add_argument("--decode-only", action="store_true",
                    help="skip diffusion; decode from --raw-source raw/*.png")
    ap.add_argument("--raw-source", default=None,
                    help="raw/ parent dir for --decode-only (default: rgb baseline sibling)")
    ap.add_argument("--refine", action="store_true",
                    help="apply lightweight post-refinement after decode")
    ap.add_argument("--refine-only", action="store_true",
                    help="skip diffusion; refine cached preds from --pred-source")
    ap.add_argument("--pred-source", default=None,
                    help="pred/ parent dir for --refine-only (default: sibling without _refined)")
    ap.add_argument("--refine-window", type=int, default=5,
                    help="mode-filter window size (odd, default 5)")
    ap.add_argument("--refine-min-area", type=int, default=100,
                    help="drop blobs smaller than this many pixels")
    ap.add_argument("--refine-no-mode", action="store_true",
                    help="skip mode filter, only remove small blobs")
    ap.add_argument("--refine-no-blobs", action="store_true",
                    help="skip blob removal, only mode filter")
    ap.add_argument("--hierarchical", action="store_true",
                    help="coarse super-cat pass + fine pass(es) with category fusion")
    ap.add_argument("--hier-fine", default="single", choices=["single", "per_cat"],
                    help="fine pass mode: one pass for all classes, or one pass per super-cat")
    ap.add_argument("--ensemble", action="store_true",
                    help="majority-vote ensemble over multiple inference seeds")
    ap.add_argument("--ensemble-seeds", default="0,1",
                    help="comma-separated seeds for --ensemble (default: 0,1)")
    ap.add_argument("--ensemble-seed0-source", default=None,
                    help="existing pred/ parent for seed 0 (skip re-inference)")
    ap.add_argument("--ensemble-only", action="store_true",
                    help="only vote; require all per-seed preds cached")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    args.ensemble_refine = args.refine
    D.configure(args.dataset)

    if args.prompt_file:
        codec.set_prompt_template(args.prompt_file)
        log.info("prompt template: %s", args.prompt_file)

    default_out = Path(__file__).resolve().parents[1] / "output"
    out_dir = _resolve_out_dir(args, default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        _merge(out_dir, args.n_shards)
        return

    pairs = data.discover(args.data)
    all_indices = _resolve_all_indices(len(pairs), args)
    indices = _shard_indices(all_indices, args.shard_id, args.n_shards)
    log.info("data=%s total=%d subset=%d shard=%d/%d -> %d samples",
             args.data, len(pairs), len(all_indices), args.shard_id, args.n_shards, len(indices))

    subset_path = Path(args.subset_file) if args.subset_file else out_dir / "subset_indices.json"
    if args.shard_id == 0 and not subset_path.exists():
        subset_path.parent.mkdir(parents=True, exist_ok=True)
        subset_path.write_text(json.dumps({
            "indices": all_indices,
            "subset_seed": args.subset_seed,
            "n_samples": len(all_indices),
            "paths": [[str(pairs[i][0]), str(pairs[i][1])] for i in all_indices],
        }, indent=2), encoding="utf-8")
        log.info("saved subset -> %s", subset_path)

    model = None
    need_model = not (args.refine_only or args.decode_only)
    if args.ensemble and args.ensemble_only:
        need_model = False
    if need_model:
        model = build_model(args.backend, model_path=args.model, device=args.device,
                            steps=args.steps, true_cfg_scale=args.cfg, seed=args.seed)
    elif args.decode_only:
        log.info("decode-only: loading raw from %s", _raw_source_dir(args, out_dir) / "raw")
    elif args.refine_only:
        log.info("refine-only: loading preds from %s", _pred_source_dir(args, out_dir) / "pred")
    elif args.ensemble:
        log.info("ensemble: seed0=%s", _seed_pred_dir(out_dir, 0, args))

    t0 = time.time()
    if args.ensemble:
        rows = evaluate_ensemble(model, pairs, indices, out_dir, args.vis, args,
                                 use_cache=args.use_cache)
    elif args.hierarchical and not (args.refine_only or args.decode_only):
        rows = evaluate_hierarchical(model, pairs, indices, out_dir, args.vis, args,
                                     use_cache=args.use_cache)
    else:
        rows = evaluate(model, pairs, indices, out_dir, args.vis, args,
                        use_cache=args.use_cache)
    elapsed = time.time() - t0

    meta = {
        "model": args.model, "backend": args.backend, "dataset": args.dataset,
        "data": args.data,
        "n_samples": len(indices), "steps": args.steps, "cfg": args.cfg,
        "seed": args.seed, "shard_id": args.shard_id, "n_shards": args.n_shards,
        "elapsed_sec": round(elapsed, 1),
        "refine": args.refine or args.refine_only,
        "refine_window": args.refine_window,
        "refine_min_area": args.refine_min_area,
        "palette_tag": PALETTE_TAG,
        "decode_mode": args.decode_mode,
        "save_raw": args.save_raw,
        "hierarchical": args.hierarchical,
        "hier_fine": args.hier_fine if args.hierarchical else None,
        "ensemble": args.ensemble,
        "ensemble_seeds": args.ensemble_seeds if args.ensemble else None,
        "prompt_file": args.prompt_file,
        "prompt_tag": args.prompt_tag,
        "subset_file": args.subset_file,
        "subset_seed": args.subset_seed,
        "subset_n": len(all_indices),
    }
    res = _build_result_dict(rows, meta)

    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    _log_results(res["segmentation"], "fine")
    if "coarse_segmentation" in res:
        _log_results(res["coarse_segmentation"], "coarse pass")
    if "coarse_from_fine" in res:
        _log_results(res["coarse_from_fine"], "coarse from fine")
    log.info("saved -> %s  (%.1fs, %.1fs/img)", out_dir / name, elapsed,
             elapsed / max(len(indices), 1))


if __name__ == "__main__":
    main()
