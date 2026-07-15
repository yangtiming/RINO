"""SD* baseline reproduction: raw Stable Diffusion 1.5, caption-only, no pose.

Reproduces the "SD*" row in Stable-Pose Table 1 (AP 0.24 / CAP 55.71 /
PCE 2.30 / FID 11.53 / KID 3.36 / CLIP 33.33). The `*` means "released
checkpoint, no fine-tuning" — pure zero-shot text-to-image with the same
Human-Art caption; no ControlNet, no pose conditioning.

Runs on the same stratified image_ids so results are directly comparable
against our three zero-shot editors (Qwen / FireRed / LongCat).
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
from data import discover  # noqa: E402

TARGET = 512


def stratified_subset(samples, n_total: int, seed: int = 42):
    """Same stratified interleave as run.py: round-robin across scenarios."""
    from collections import defaultdict
    import random
    buckets = defaultdict(list)
    for i, s in enumerate(samples):
        buckets[s.scenario].append(i)
    rng = random.Random(seed)
    for v in buckets.values():
        rng.shuffle(v)
    scns = sorted(buckets)
    out = []
    pos = {scn: 0 for scn in scns}
    while len(out) < n_total:
        made = False
        for scn in scns:
            if pos[scn] < len(buckets[scn]):
                out.append(buckets[scn][pos[scn]])
                pos[scn] += 1
                made = True
                if len(out) >= n_total:
                    break
        if not made:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/path/to/dataset/HumanArt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sd", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=50)     # Stable-Pose paper §4: DDIM 50 steps
    ap.add_argument("--cfg",   type=float, default=7.5)
    ap.add_argument("--seed",  type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "pred").mkdir(parents=True, exist_ok=True)

    samples = discover(args.data)
    picks = stratified_subset(samples, args.n)
    subset = [samples[i] for i in picks]
    from collections import Counter
    print(f"[sd-baseline] n={len(subset)} scenarios={dict(Counter(s.scenario for s in subset))}")

    from diffusers import StableDiffusionPipeline
    print(f"[sd-baseline] loading {args.sd}", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        args.sd, torch_dtype=torch.float16, safety_checker=None)
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)
    g = torch.Generator(device=args.device).manual_seed(args.seed)

    t0 = time.time()
    for i, s in enumerate(subset):
        cache = out / "pred" / f"{s.image_id}.png"
        if cache.exists() and cache.stat().st_size > 0:
            continue
        img = pipe(prompt=s.prompt,
                   num_inference_steps=args.steps,
                   guidance_scale=args.cfg,
                   generator=g,
                   height=TARGET, width=TARGET).images[0]
        img.save(cache, format="PNG")
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(subset)}] ({(time.time()-t0)/60:.1f}m)", flush=True)
    print(f"[sd-baseline] DONE {len(subset)} in {(time.time()-t0)/60:.1f}m -> {out}")


if __name__ == "__main__":
    main()
