#!/usr/bin/env python3
"""clean-FID (Parmar et al., CVPR 2022) + CLIP-Score for a RINO run, matching
ControlNet++ exactly:
  - FID: clean-FID (mode='clean') at 512, averaged over the 4 generated groups
    (eval/eval_fid.py). The re-extracted *_edge.png condition maps are excluded
    from the generated image set.
  - CLIP-Score: openai/clip-vit-base-patch16 (ViT-B/16, the id hard-coded in
    eval/eval_clip.py), mean of 100*cos over all generations (4 groups). Computed
    directly with transformers CLIPModel (torchmetrics' CLIPScore is broken vs the
    env's transformers).

Modes: predownload (fetch weights, online) | run (compute FID + CLIP).
"""
import argparse
import json
from pathlib import Path

CLIP_DEFAULT = "openai/clip-vit-base-patch16"


def load_captions(merged):
    caps = {}
    with (merged / "metadata.jsonl").open() as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                caps[str(r["uid"])] = str(r["caption"])
    return caps


def rgb_only(gen_dir):
    return [p for p in sorted(gen_dir.glob("*.png")) if not p.name.endswith("_edge.png")]


def link_rgb_dir(merged, group):
    """Build (refresh) a symlink dir holding only the generated RGB pngs."""
    gen_dir = merged / "images" / f"group_{group}"
    rgb = rgb_only(gen_dir)
    link_dir = merged / f"_fid_rgb_g{group}"
    link_dir.mkdir(exist_ok=True)
    for f in link_dir.glob("*.png"):
        try:
            f.unlink()
        except OSError:
            pass
    for p in rgb:
        (link_dir / p.name).symlink_to(p)
    return link_dir, rgb


def compute_clip(rgb_paths, caps, clip_model_id, device, batch=64):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(clip_model_id).to(device).eval()
    proc = CLIPProcessor.from_pretrained(clip_model_id)
    total, n = 0.0, 0
    for i in range(0, len(rgb_paths), batch):
        chunk = rgb_paths[i:i + batch]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        texts = [caps.get(p.stem, "") for p in chunk]
        inputs = proc(text=texts, images=imgs, return_tensors="pt",
                      padding=True, truncation=True, max_length=77).to(device)
        with torch.no_grad():
            out = model(**inputs)
        img = out.image_embeds
        txt = out.text_embeds
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        cos = (img * txt).sum(dim=-1)
        total += float((100.0 * cos).sum())
        n += len(chunk)
    return total / max(n, 1)


def cmd_predownload(args):
    import torch
    from cleanfid.features import build_feature_extractor
    from transformers import CLIPModel, CLIPProcessor
    build_feature_extractor(args.fid_mode, torch.device("cpu"))
    CLIPModel.from_pretrained(args.clip_model)
    CLIPProcessor.from_pretrained(args.clip_model)
    print(f"predownload OK: clean-fid({args.fid_mode}) Inception + CLIP {args.clip_model}", flush=True)


def cmd_run(args):
    import numpy as np
    import torch
    from cleanfid.fid import get_folder_features, frechet_distance, build_feature_extractor

    merged = Path(args.merged_dir)
    real_dir = merged / "real"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_model = build_feature_extractor(args.fid_mode, device, use_dataparallel=False)

    def feats(folder):
        f = get_folder_features(str(folder), feat_model, num_workers=8,
                                batch_size=args.batch_size, device=device,
                                mode=args.fid_mode, verbose=False)
        return np.asarray(f)

    real_f = feats(real_dir)
    mu_r, sig_r = real_f.mean(0), np.cov(real_f, rowvar=False)

    fids, all_rgb = [], []
    for g in range(args.num_groups):
        link_dir, rgb = link_rgb_dir(merged, g)
        if not rgb:
            continue
        gen_f = feats(link_dir)
        mu_g, sig_g = gen_f.mean(0), np.cov(gen_f, rowvar=False)
        fids.append(float(frechet_distance(mu_r, sig_r, mu_g, sig_g)))
        all_rgb.extend(rgb)
        print(f"group {g}: gen={len(rgb)} fid={fids[-1]:.3f}", flush=True)

    fid_val = float(np.mean(fids))
    caps = load_captions(merged)
    clip_val = compute_clip(all_rgb, caps, args.clip_model, str(device), batch=args.batch_size)

    res = {"fid_cleanfid": fid_val, "fid_per_group": fids, "fid_mode": args.fid_mode,
           "clip_score": float(clip_val), "clip_model": args.clip_model,
           "num_groups": args.num_groups, "n_real": int(len(real_f)),
           "n_gen_total": len(all_rgb)}
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["predownload", "run"], required=True)
    ap.add_argument("--merged-dir")
    ap.add_argument("--num-groups", type=int, default=4)
    ap.add_argument("--fid-mode", default="clean")
    ap.add_argument("--clip-model", default=CLIP_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.mode == "predownload":
        cmd_predownload(args)
    else:
        if not args.merged_dir or not args.out:
            raise SystemExit("--merged-dir and --out required for run mode")
        cmd_run(args)


if __name__ == "__main__":
    main()
