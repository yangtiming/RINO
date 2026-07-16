"""Driver that runs Stable-Pose's OFFICIAL `QualityMetrics` class UNMODIFIED
on our single-image (512x512) preds, per scenario, averaging over 19
scenarios to reproduce paper Table 1's FID/KID aggregation.

We only supply:
- the pred loading / batching (their expected input: (B, 3, 299, 299) tensor
  after their Resize(299) + ToTensor + Normalize — copied verbatim from
  their __main__ block, no CenterCrop, matching how they scored baselines)
- the per-scenario loop + mean aggregation (same as their __main__)
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms as TF
from PIL import Image
from tqdm.auto import tqdm

_HPG = Path(__file__).resolve().parent.parent.parent  # human_pose_generation/
sys.path.insert(0, str(_HPG / "third_party" / "StablePose"))
from utils.metrics.quality_metrics import QualityMetrics  # THEIR class, unmodified

# Their __main__ transform (see StablePose/eval_quality.py):
#   TF.Resize(299), TF.ToTensor(), TF.Normalize(ImageNet)
# (Note: real-side __init__ transform adds CenterCrop(299); for 512x512
# preds Resize(299) already yields 299x299 so CenterCrop is a no-op —
# our numbers are directly comparable to Stable-Pose Table 1.)
FID_TX = TF.Compose([
    TF.Resize(299),
    TF.ToTensor(),
    TF.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def scenarios_from_valjsons(val_jsons_dir: Path):
    return sorted(p.stem for p in val_jsons_dir.glob("*.json"))


def load_scenario_preds(pred_dir: Path, val_json_path: Path):
    """For each entry in val_json, if we have <image_id>.png in pred_dir,
    return the transformed tensor batch (B, 3, 299, 299)."""
    meta = json.loads(val_json_path.read_text())
    key_list = list(meta.keys())
    imgs = []
    for k in key_list:
        p = pred_dir / f"{k}.png"
        if not p.exists():
            continue
        imgs.append(FID_TX(Image.open(p).convert("RGB")).unsqueeze(0))
    if not imgs:
        return None
    return torch.concat(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/path/to/dataset/HumanArt",
                    help="path_to_HumanArt (their refer_dataset_base_dir)")
    ap.add_argument("--val-jsons",
                    default=str(_HPG / "third_party/StablePose/val_jsons"))
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fid-feature", type=int, default=64,
                    help="paper metrics.yaml: 64")
    ap.add_argument("--kid-subset", type=int, default=200,
                    help="paper eval_quality __main__: 200")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert len(args.pred) == len(args.labels)

    val_dir = Path(args.val_jsons)
    scns = scenarios_from_valjsons(val_dir)
    print(f"[eval] {len(scns)} scenarios")

    results = {}
    for label, pd in zip(args.labels, args.pred):
        print(f"\n=== {label}  ({pd}) ===", flush=True)
        pd = Path(pd)
        per = {}
        for scn in scns:
            vj = val_dir / f"{scn}.json"
            batch = load_scenario_preds(pd, vj)
            if batch is None:
                continue
            qm = QualityMetrics(
                device=args.device,
                refer_dataset_base_dir=args.data,
                refer_dataset_json_path=str(vj),
                fid_model_feature=args.fid_feature,
                kid_subset_size=args.kid_subset,
            )
            batch = batch.to(args.device)
            metrics = qm(batch=None, output_images=batch)
            # Their compute() returns dict with long verbose keys — extract by prefix
            fid_v = kid_v = None
            for k, v in metrics.items():
                if k.startswith("Fr"): fid_v = v
                elif k.startswith("K"): kid_v = v  # may be None if subset > n
            per[scn] = {"n": batch.shape[0],
                        "FID": float(fid_v) if fid_v is not None else float("nan"),
                        "KID": float(kid_v) * 100.0 if kid_v is not None else float("nan")}
            print(f"  [{scn:15s}] n={per[scn]['n']:3d}  FID={per[scn]['FID']:7.3f}  "
                  f"KID×100={per[scn]['KID']:6.3f}", flush=True)
        fids = [v["FID"] for v in per.values() if not np.isnan(v["FID"])]
        kids = [v["KID"] for v in per.values() if not np.isnan(v["KID"])]
        results[label] = {
            "per_scenario": per,
            "overall_FID": float(np.mean(fids)) if fids else float("nan"),
            "overall_KID": float(np.mean(kids)) if kids else float("nan"),
        }
        print(f"  OVERALL  FID={results[label]['overall_FID']:.2f}  "
              f"KID×100={results[label]['overall_KID']:.2f}", flush=True)

    print("\n=== Paper aggregation (mean of per-scenario FID/KID) ===")
    print(f"{'method':<20s}  {'FID↓':>7s}  {'KID×100↓':>10s}")
    for lbl, r in results.items():
        print(f"{lbl:<20s}  {r['overall_FID']:7.2f}  {r['overall_KID']:10.2f}")
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
