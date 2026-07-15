"""Run DSINE (CVPR'24 SOTA surface normals) through OUR codebase's data + metric.

DSINE outputs unit normals directly. We feed them into the SAME calibrate
(48-convention) + metrics path the Qwen pipeline uses, so DSINE and Qwen are
scored by one identical ruler.

    python run_baseline_dsine.py --data <root> [--max-samples N]
"""
import sys, os, argparse, json, time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data, codec, metrics as M, run

DSINE_REPO = os.environ.get("DSINE_REPO")
if not DSINE_REPO:
    sys.exit("set DSINE_REPO=/path/to/DSINE (clone of baegwangbin/DSINE, with checkpoints/dsine.pt)")
CKPT = os.environ.get("DSINE_CKPT", f"{DSINE_REPO}/checkpoints/dsine.pt")
N_CALIB = 20
sys.path.insert(0, DSINE_REPO)


def build_dsine():
    """Replicate projects/dsine/test_minimal.py model build (exp001_cvpr2024)."""
    import utils.utils as dutils
    from models.dsine.v02 import DSINE_v02
    args = SimpleNamespace(
        NNET_output_dim=3, NNET_feature_dim=64, NNET_hidden_dim=64,
        NNET_encoder_B=5, NNET_decoder_NF=2048, NNET_decoder_BN=False,
        NNET_decoder_down=8, NNET_learned_upsampling=True,
        NRN_prop_ps=5, NRN_num_iter_train=5, NRN_num_iter_test=5, NRN_ray_relu=True,
    )
    model = DSINE_v02(args).to("cuda")
    model = dutils.load_checkpoint(CKPT, model)
    model.eval()
    model.pixel_coords = model.pixel_coords.to("cuda")
    return model


_NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def dsine_predict(model, image):
    """PIL -> (H,W,3) unit normals in DSINE's camera convention."""
    import utils.utils as dutils
    from utils.projection import intrins_from_fov
    img = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to("cuda")
    _, _, H, W = img.shape
    l, r, t, b = dutils.get_padding(H, W)
    img = F.pad(img, (l, r, t, b), mode="constant", value=0.0)
    img = _NORM(img)
    intrins = intrins_from_fov(new_fov=60.0, H=H, W=W, device="cuda").unsqueeze(0)
    intrins[:, 0, 2] += l
    intrins[:, 1, 2] += t
    with torch.no_grad():
        pred = model(img, intrins=intrins)[-1]
        pred = pred[:, :, t:t + H, l:l + W]
    pred = pred[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)  # (H,W,3) in [-1,1]
    unit, _ = codec.to_unit(pred)
    return unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    samples = data.discover(args.data)
    if args.max_samples:
        samples = samples[:args.max_samples]
    if (Path(args.data) / "ibims.marker").exists():
        dkind = "ibims"
    elif any(p.is_dir() and p.name.startswith("scene_") for p in Path(args.data).iterdir()):
        dkind = "diode"
    else:
        dkind = "nyuv2"
    out_dir = Path(args.output) if args.output else (HERE.parent / "output" / f"dsine_full_{dkind}")
    (out_dir / "pred").mkdir(parents=True, exist_ok=True)
    print(f"data={args.data} kind={dkind} n={len(samples)}", flush=True)

    model = build_dsine()

    def predict(sample):
        image, gt_raw, gt_mask = data.load(sample)
        gt_unit, gt_valid = codec.to_unit(gt_raw)
        sid = sample["image"].stem
        cache = out_dir / "pred" / f"{sid}.npy"
        if cache.exists():
            pu = np.load(cache)
        else:
            pu = dsine_predict(model, image)
            np.save(cache, pu)
        pu = run._resize_unit(pu, gt_unit.shape[:2])
        valid = gt_valid & gt_mask if gt_mask is not None else gt_valid
        return pu, gt_unit, valid

    t0 = time.time()
    triples = [predict(s) for s in samples[:N_CALIB]]
    perm, signs, cmean = M.calibrate(triples)
    print(f"calibrated perm={perm} signs={signs} (mean={cmean:.2f} deg)", flush=True)

    rows = []
    for k, s in enumerate(samples):
        pu, gu, valid = predict(s)
        m = M.metrics(pu, gu, valid, perm, signs)
        if m:
            rows.append(m)
        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(samples)}", flush=True)
    avg = M.average(rows)

    res = {"normals": avg,
           "meta": {"model": "DSINE", "data": args.data, "kind": dkind,
                    "n_samples": len(rows),
                    "convention": {"perm": list(perm), "signs": list(signs)},
                    "protocol": "OUR metrics (48-convention calibrate + angular error)",
                    "elapsed_sec": round(time.time() - t0, 1)}}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(f"\n=== DSINE on {dkind} (n={len(rows)}, OUR codebase metric) ===")
    print(f"  Mean={avg['mean']:.2f}  Median={avg['median']:.2f}  RMSE={avg['rmse']:.2f}  "
          f"<11.25={avg['acc_11.25']:.3f} <22.5={avg['acc_22.5']:.3f} <30={avg['acc_30']:.3f}")
    print(f"saved -> {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
