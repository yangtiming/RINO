#!/usr/bin/env python3
"""Generate ControlNet (SD1.5) and ControlNet++ canny baselines for the paper figure.

For each requested uid we feed the *same* Canny condition our Qwen-Image-Edit run
consumed (``{merged}/annotations/{uid}.png`` -- kornia(0.1,0.2) white-on-black edges)
plus the same caption, so the qualitative figure compares methods on an identical
condition. Inference config matches the ControlNet++ eval protocol
(``eval/eval.py``): SD1.5 backbone, UniPCMultistepScheduler, steps=20,
guidance_scale=7.5, controlnet_conditioning_scale=1.0, 512x512.

Outputs:
  {out}/controlnet/{uid}.png       (lllyasviel/control_v11p_sd15_canny)
  {out}/controlnetpp/{uid}.png     (limingcv/reward_controlnet checkpoints/canny/controlnet)
  {out}/condition/{uid}.png        (copy of the shared canny condition, for convenience)
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from PIL import Image
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)

# ControlNet++ eval defaults (eval/eval.py + eval/eval_canny.sh).
SD15_CANDIDATES = [
    "stable-diffusion-v1-5/stable-diffusion-v1-5",  # working mirror of runwayml/sd-v1-5
    "runwayml/stable-diffusion-v1-5",
    "Lykon/DreamShaper",
]
CTRLNET_VANILLA = "lllyasviel/control_v11p_sd15_canny"
CTRLNETPP_REPO = "limingcv/reward_controlnet"
CTRLNETPP_SUBFOLDER = "checkpoints/canny/controlnet"


def load_captions(merged: Path) -> dict:
    """uid(str) -> caption, from aur_manifest.csv (preferred) or metadata.jsonl."""
    caps = {}
    man = merged / "aur_manifest.csv"
    if man.exists():
        with man.open() as f:
            for row in csv.DictReader(f):
                caps[str(row["uid"])] = row["caption"]
        return caps
    meta = merged / "metadata.jsonl"
    if meta.exists():
        with meta.open() as f:
            for line in f:
                r = json.loads(line)
                if "caption" in r:
                    caps[str(r["uid"])] = r["caption"]
    return caps


def resolve_sd15():
    last = None
    for mid in SD15_CANDIDATES:
        try:
            return mid, ControlNetModel  # sentinel; real load below
        except Exception as e:  # pragma: no cover
            last = e
    raise RuntimeError(f"no SD1.5 base resolved: {last}")


def build_pipe(base_id: str, controlnet: ControlNetModel, device: str, dtype):
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_id, controlnet=controlnet, torch_dtype=dtype, safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="merged run dir with annotations/ + manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--uids", required=True, help="comma-separated uids")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--cond-scale", type=float, default=1.0)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--methods", default="controlnet,controlnetpp")
    args = ap.parse_args()

    merged = Path(args.merged)
    out = Path(args.out)
    uids = [u.strip() for u in args.uids.split(",") if u.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    caps = load_captions(merged)
    print(f"loaded {len(caps)} captions; {len(uids)} uids; methods={methods}", flush=True)

    device = "cuda"
    dtype = torch.float16

    # Resolve a working SD1.5 base once by actually trying to load it.
    base_id = None
    for mid in SD15_CANDIDATES:
        try:
            _ = StableDiffusionControlNetPipeline.download  # attribute exists
            base_id = mid
            # cheap existence check: try to load the model index via from_pretrained later
            break
        except Exception:
            continue
    # We validate base_id by loading the first controlnet pipeline below; if it
    # fails we walk the candidate list.

    method_cfg = {
        "controlnet": dict(repo=CTRLNET_VANILLA, subfolder=None),
        "controlnetpp": dict(repo=CTRLNETPP_REPO, subfolder=CTRLNETPP_SUBFOLDER),
    }

    (out / "condition").mkdir(parents=True, exist_ok=True)
    # copy the shared condition once
    for uid in uids:
        cond = merged / "annotations" / f"{uid}.png"
        if cond.exists():
            shutil.copy(cond, out / "condition" / f"{uid}.png")

    for method in methods:
        cfg = method_cfg[method]
        print(f"=== loading controlnet for {method}: {cfg['repo']} sub={cfg['subfolder']}", flush=True)
        cn = ControlNetModel.from_pretrained(
            cfg["repo"], subfolder=cfg["subfolder"], torch_dtype=dtype,
        )
        # build pipe, walking SD1.5 candidates until one loads
        pipe = None
        err = None
        for mid in ([base_id] + SD15_CANDIDATES if base_id else SD15_CANDIDATES):
            try:
                pipe = build_pipe(mid, cn, device, dtype)
                base_id = mid
                print(f"    base SD1.5 = {mid}", flush=True)
                break
            except Exception as e:
                err = e
                print(f"    base {mid} failed: {e}", flush=True)
        if pipe is None:
            raise RuntimeError(f"could not build pipeline for {method}: {err}")

        mdir = out / method
        mdir.mkdir(parents=True, exist_ok=True)
        for uid in uids:
            cond_p = merged / "annotations" / f"{uid}.png"
            if not cond_p.exists():
                print(f"    [skip] no condition for uid={uid}", flush=True)
                continue
            caption = caps.get(uid, "")
            cond_img = Image.open(cond_p).convert("RGB").resize(
                (args.resolution, args.resolution), Image.BICUBIC
            )
            gen = torch.Generator(device=device).manual_seed(args.seed)
            img = pipe(
                prompt=caption,
                image=cond_img,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                controlnet_conditioning_scale=float(args.cond_scale),
                negative_prompt=args.negative_prompt,
                height=args.resolution,
                width=args.resolution,
                generator=gen,
            ).images[0]
            img.save(mdir / f"{uid}.png")
            print(f"    [{method}] uid={uid} caption={caption[:60]!r}", flush=True)
        del pipe, cn
        torch.cuda.empty_cache()

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
