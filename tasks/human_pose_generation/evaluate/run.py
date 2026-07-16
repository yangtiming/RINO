"""Zero-shot human-pose conditioned image generation (Human-Art val).

    python evaluate/run.py --model /ckpt/Qwen-Image-Edit-2511 --backend qwen \\
        --data $DATA_ROOT
    python evaluate/run.py --data ... --max-samples 5            # smoke
    python evaluate/run.py --data ... --n-shards 8 --shard-id 0  # one GPU
    python evaluate/run.py --data ... --n-shards 8 --merge       # combine shards

For every (skeleton-rendered-from-GT, caption) pair in Human-Art val (4,750
samples), we feed the editor `(skeleton_image, prompt)` and cache the 512x512
output PNG under `pred/<image_id>.png`. The eval (Stage 3, official HumanSD
protocol) is in `eval_official.py` — call it directly or via `--eval-official`.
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
from core import available, build_model  # noqa: E402

sys.path.insert(0, str(_HERE))
import codec  # noqa: E402
import data   # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("hpg")

PROMPT_FILE = _HERE / "prompt.txt"
N_SAMPLES = 5         # number of pred_samples strips kept in git
TARGET_SIZE = 512     # every editor receives a 512x512 skeleton input


def _shard(samples, shard_id, n_shards, limit, seed=42):
    """Stratified-interleave so any prefix of the run is balanced across the
    19 Human-Art scenarios.

    Within each scenario, shuffle deterministically with `seed`, then
    round-robin scenarios. Finally take every n_shards-th sample for this
    shard. Result: at any partial-progress point, all shards together cover
    each scenario uniformly.
    """
    from collections import defaultdict
    import random
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        buckets[s.scenario].append(i)
    rng = random.Random(seed)
    for v in buckets.values():
        rng.shuffle(v)
    # round-robin across scenarios (sorted for determinism)
    scns = sorted(buckets.keys())
    interleaved: list[int] = []
    pos = {scn: 0 for scn in scns}
    while True:
        added = False
        for scn in scns:
            if pos[scn] < len(buckets[scn]):
                interleaved.append(buckets[scn][pos[scn]])
                pos[scn] += 1
                added = True
        if not added:
            break
    if limit:
        interleaved = interleaved[:limit]
    return interleaved[shard_id::n_shards]


def _render_skeleton_canvas(sample) -> Image.Image:
    """GT keypoints -> HumanSD-style skeleton -> 512x512 PIL."""
    img = sample.load_image()
    kpts = sample.load_keypoints()
    sk = codec.render_skeleton_rgb(kpts, img.height, img.width)
    return Image.fromarray(sk).resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)


def _predict(model, sample, prompt_tpl: str, pred_dir: Path) -> tuple[Image.Image, Image.Image]:
    """Render skeleton, run editor (cached), return (skeleton, generated)."""
    cache = pred_dir / f"{sample.image_id}.png"
    skeleton = _render_skeleton_canvas(sample)
    if cache.exists() and cache.stat().st_size > 0:
        gen = Image.open(cache).convert("RGB")
        return skeleton, gen
    prompt = prompt_tpl.format(prompt=sample.prompt)
    gen = model.edit(image=skeleton, prompt=prompt)
    gen = gen.convert("RGB").resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
    gen.save(cache, format="PNG", optimize=False)
    return skeleton, gen


def generate(model, samples, indices, out_dir, args):
    pred_dir, vis_dir = out_dir / "pred", out_dir / "vis"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    prompt_tpl = (Path(args.prompt) if args.prompt else PROMPT_FILE) \
        .read_text(encoding="utf-8").strip()
    (out_dir / "prompt.txt").write_text(prompt_tpl, encoding="utf-8")

    from tqdm.auto import tqdm
    n_done = n_fail = 0
    for n, i in enumerate(tqdm(indices, desc=f"hpg {args.backend}")):
        s = samples[i]
        try:
            skeleton, gen = _predict(model, s, prompt_tpl, pred_dir)
            n_done += 1
        except Exception as e:
            n_fail += 1
            log.warning("[fail] %s: %s", s.image_id, e)
            continue
        if args.vis and n < N_SAMPLES:
            real = s.load_image().resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
            strip = np.concatenate(
                [np.asarray(real), np.asarray(skeleton), np.asarray(gen)], axis=1)
            Image.fromarray(strip).save(vis_dir / f"{s.image_id}_compare.png")
    return n_done, n_fail


def _samples_from_vis(out_dir):
    """Copy first 5 compare strips to pred_samples/ (git-tracked sanity)."""
    vis_dir, dst = out_dir / "vis", out_dir / "pred_samples"
    strips = sorted(vis_dir.glob("*_compare.png"))[:N_SAMPLES]
    if not strips:
        return
    dst.mkdir(parents=True, exist_ok=True)
    for s in strips:
        (dst / s.name).write_bytes(s.read_bytes())


def _merge(out_dir, n_shards):
    meta, totals = None, {"done": 0, "fail": 0}
    for sid in range(n_shards):
        p = out_dir / f"results_shard{sid}.json"
        if not p.exists():
            log.warning("missing %s", p.name); continue
        d = json.loads(p.read_text())
        meta = meta or d.get("meta")
        totals["done"] += int(d.get("done", 0))
        totals["fail"] += int(d.get("fail", 0))
    res = {**totals}
    if meta:
        meta["n_samples"] = totals["done"] + totals["fail"]
        res["meta"] = meta
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    _samples_from_vis(out_dir)
    log.info("=== merged %d shards: done=%d fail=%d ===",
             n_shards, totals["done"], totals["fail"])


def main():
    ap = argparse.ArgumentParser(description="Zero-shot pose-conditioned generation")
    ap.add_argument("--model", default="meituan-longcat/LongCat-Image-Edit")
    ap.add_argument("--backend", default="longcat", choices=available())
    ap.add_argument("--data", help="Human-Art DATA_ROOT (images/ + pose/)")
    ap.add_argument("--scenarios", default=None,
                    help="comma-separated scenario whitelist; default = all 19")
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

    default_out = _HERE.parent / "output"
    out_dir = Path(args.output) if args.output else (
        default_out / f"{Path(args.model.rstrip('/')).name}_full_humanart")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        _merge(out_dir, args.n_shards)
        return

    scns = args.scenarios.split(",") if args.scenarios else None
    samples = data.discover(args.data, scenarios=scns)
    indices = _shard(samples, args.shard_id, args.n_shards, args.max_samples)
    log.info("data=%s total=%d shard=%d/%d -> %d samples",
             args.data, len(samples), args.shard_id, args.n_shards, len(indices))

    model = build_model(args.backend, model_path=args.model, device=args.device,
                        steps=args.steps, true_cfg_scale=args.cfg, seed=args.seed)

    t0 = time.time()
    n_done, n_fail = generate(model, samples, indices, out_dir, args)
    elapsed = time.time() - t0

    res = {"done": n_done, "fail": n_fail,
           "meta": {
               "model": args.model, "backend": args.backend, "data": args.data,
               "n_samples": len(indices), "steps": args.steps, "cfg": args.cfg,
               "seed": args.seed, "shard_id": args.shard_id, "n_shards": args.n_shards,
               "elapsed_sec": round(elapsed, 1),
           }}
    name = f"results_shard{args.shard_id}.json" if args.n_shards > 1 else "results.json"
    (out_dir / name).write_text(json.dumps(res, indent=2))
    log.info("done=%d fail=%d -> %s/%s", n_done, n_fail, out_dir, name)

    if args.n_shards == 1:
        _samples_from_vis(out_dir)


if __name__ == "__main__":
    main()
