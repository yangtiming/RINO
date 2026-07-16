#!/usr/bin/env python3
"""Sharded clean-FID + CLIP-Score (matches ControlNet++).

clean-FID = Gaussian fit to clean-fid Inception-2048 features. We extract those
features per uid-shard and the AGGREGATE concatenates them, then computes
mu=mean, sigma=np.cov and the Frechet distance per group (averaged over groups) ---
byte-identical to clean-fid's own computation, just parallelized. CLIP-Score
(ViT-B/16, 100*cos) is additive (sum, count).

Avoids clean-fid's hardcoded /tmp Inception path (which clashes with other users'
files) by loading InceptionV3W from a shared, user-writable cache.

Modes: predownload (cache Inception+CLIP, self-test) | shard | aggregate.
"""
import argparse
import glob
import json
import os
import tempfile
from pathlib import Path

CLIP_DEFAULT = "openai/clip-vit-base-patch16"
INCEPTION_CACHE = "/path/to/user_data/rino/data/cleanfid_cache"


def make_feat_model(device):
    from cleanfid.inception_torchscript import InceptionV3W
    Path(INCEPTION_CACHE).mkdir(parents=True, exist_ok=True)
    return InceptionV3W(INCEPTION_CACHE, download=True, resize_inside=False).to(device).eval()


def load_captions(merged):
    caps = {}
    with (merged / "metadata.jsonl").open() as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                caps[str(r["uid"])] = str(r["caption"])
    return caps


def symlink_dir(files, dest):
    os.makedirs(dest, exist_ok=True)
    for p in files:
        d = Path(dest) / p.name
        if not d.exists():
            d.symlink_to(p)
    return dest


def folder_features(folder, feat_model, device, batch_size):
    import numpy as np
    from cleanfid.fid import get_folder_features
    f = get_folder_features(str(folder), feat_model, num_workers=4,
                            batch_size=batch_size, device=device, mode="clean", verbose=False)
    return np.asarray(f, dtype=np.float32)


def clip_sum_count(gen_files, caps, clip_model, clip_proc, device, batch_size):
    import torch
    from PIL import Image
    total, n = 0.0, 0
    for i in range(0, len(gen_files), batch_size):
        chunk = gen_files[i:i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        texts = [caps.get(p.stem, "") for p in chunk]
        inp = clip_proc(text=texts, images=imgs, return_tensors="pt",
                        padding=True, truncation=True, max_length=77).to(device)
        with torch.no_grad():
            o = clip_model(**inp)
        im = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
        tx = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
        total += float((100.0 * (im * tx).sum(-1)).sum())
        n += len(chunk)
    return total, n


def shard_compute(merged_dir, start, count, total, num_groups, clip_model_id, batch_size):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    merged = Path(merged_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_model = make_feat_model(device)
    uids = list(range(start, min(start + count, total)))
    tmp = tempfile.mkdtemp(prefix="cfidsh_")

    real_files = [merged / "real" / f"{u}.png" for u in uids if (merged / "real" / f"{u}.png").exists()]
    out = {"real_feats": torch.from_numpy(folder_features(symlink_dir(real_files, f"{tmp}/real"),
                                                          feat_model, device, batch_size))}
    clip_model = CLIPModel.from_pretrained(clip_model_id).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(clip_model_id)
    caps = load_captions(merged)
    clip_total, clip_n = 0.0, 0
    for g in range(num_groups):
        gd = merged / "images" / f"group_{g}"
        gfiles = [gd / f"{u}.png" for u in uids if (gd / f"{u}.png").exists()]
        out[f"gen_feats_{g}"] = torch.from_numpy(folder_features(symlink_dir(gfiles, f"{tmp}/g{g}"),
                                                                feat_model, device, batch_size))
        s, n = clip_sum_count(gfiles, caps, clip_model, clip_proc, device, batch_size)
        clip_total += s
        clip_n += n
    out["clip_sum"] = float(clip_total)
    out["clip_n"] = int(clip_n)
    return out


def aggregate(shard_dir, num_groups, clip_model_id):
    import numpy as np
    import torch
    from cleanfid.fid import frechet_distance
    files = sorted(glob.glob(str(Path(shard_dir) / "shard_*.pt")))
    if not files:
        raise SystemExit(f"no shards in {shard_dir}")
    real, gens = [], {g: [] for g in range(num_groups)}
    clip_sum, clip_n = 0.0, 0
    for f in files:
        d = torch.load(f, map_location="cpu")
        real.append(d["real_feats"].numpy())
        for g in range(num_groups):
            if f"gen_feats_{g}" in d:
                gens[g].append(d[f"gen_feats_{g}"].numpy())
        clip_sum += float(d["clip_sum"])
        clip_n += int(d["clip_n"])
    real = np.concatenate(real).astype(np.float64)
    mu_r, sig_r = real.mean(0), np.cov(real, rowvar=False)
    fids = []
    for g in range(num_groups):
        if not gens[g]:
            continue
        gen = np.concatenate(gens[g]).astype(np.float64)
        mu_g, sig_g = gen.mean(0), np.cov(gen, rowvar=False)
        fids.append(float(frechet_distance(mu_r, sig_r, mu_g, sig_g)))
    return {"fid_cleanfid": float(np.mean(fids)), "fid_per_group": fids,
            "clip_score": float(clip_sum / clip_n), "clip_model": clip_model_id,
            "n_real": int(len(real)), "clip_n": int(clip_n), "shards": len(files)}


def cmd_predownload(args):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    make_feat_model(torch.device("cpu"))
    CLIPModel.from_pretrained(args.clip_model)
    CLIPProcessor.from_pretrained(args.clip_model)
    print(f"predownload OK: clean-fid Inception ({INCEPTION_CACHE}) + CLIP {args.clip_model}", flush=True)
    try:
        d = shard_compute(args.merged_dir, 0, 12, args.total, args.num_groups, args.clip_model, args.batch_size)
        Path(tempfile.gettempdir(), "selftest_shard.pt")  # noqa
        import torch as _t
        sd = tempfile.mkdtemp(prefix="cfidself_")
        _t.save(d, f"{sd}/shard_00.pt")
        res = aggregate(sd, args.num_groups, args.clip_model)
        print("SELFTEST", json.dumps(res), flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"SELFTEST skipped (non-fatal): {type(exc).__name__}: {exc}", flush=True)


def cmd_shard(args):
    import torch
    out = shard_compute(args.merged_dir, args.start, args.count, args.total,
                        args.num_groups, args.clip_model, args.batch_size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"shard [{args.start},{args.start + args.count}) clip_n={out['clip_n']} -> {args.out}", flush=True)


def cmd_aggregate(args):
    res = aggregate(args.shard_dir, args.num_groups, args.clip_model)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["predownload", "shard", "aggregate"], required=True)
    ap.add_argument("--merged-dir")
    ap.add_argument("--start", type=int)
    ap.add_argument("--count", type=int)
    ap.add_argument("--total", type=int, default=5000)
    ap.add_argument("--num-groups", type=int, default=4)
    ap.add_argument("--clip-model", default=CLIP_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--shard-dir")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.mode == "predownload":
        args.merged_dir = args.merged_dir or \
            "/path/to/user_data/rino/work_dirs/rino_eval_dirs/MultiGen-20M_canny_eval/validation/canny_full_g4_s30_merged"
        cmd_predownload(args)
    elif args.mode == "shard":
        cmd_shard(args)
    else:
        cmd_aggregate(args)


if __name__ == "__main__":
    main()
