"""Run Depth Anything through OUR codebase's data + metric code.

Purpose: feed a real depth model (DA-V2) into the SAME data.py / metrics.py the
Qwen pipeline uses, so DA and Qwen are scored by one identical ruler. DA-V2-Large
is a RELATIVE (disparity) model -> use metrics.compute_official (scale+shift in
disparity space, the validated official protocol).

    python run_baseline_da.py --data <root> [--max-samples N]
"""
import sys, argparse, json, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data, metrics as M, run
from transformers import pipeline

def _max_depth(root: str, dkind: str) -> float:
    """Match the exact cap the Qwen pipeline used, per dataset."""
    r = root.lower()
    if "diode" in r:
        return 350.0 if "outdoor" in r else 10.0
    if "kitti" in dkind:
        return 80.0
    if dkind == "ibims":
        return 50.0
    return 10.0  # nyuv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Large-hf")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    samples = data.discover(args.data)
    if args.max_samples:
        samples = samples[:args.max_samples]
    dkind = data.kind(args.data)
    max_depth = _max_depth(args.data, dkind)
    # distinguish diode indoor/outdoor in the output path
    sub = dkind
    if dkind == "diode":
        sub = "diode_outdoor" if "outdoor" in args.data.lower() else "diode_indoors"
    tag = Path(args.model).name
    out_dir = Path(args.output) if args.output else (HERE.parent / "output" / f"da_full_{sub}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"data={args.data} kind={dkind} n={len(samples)} max_depth={max_depth} model={tag}")

    pipe = pipeline("depth-estimation", model=args.model,
                    device=0 if torch.cuda.is_available() else -1)

    rows = []
    t0 = time.time()
    for k, s in enumerate(samples):
        image, gt, mask = data.load(s)
        disp = pipe(image)["predicted_depth"].squeeze().cpu().numpy().astype(np.float64)  # relative=disparity
        disp = run._resize_to(disp, gt.shape)
        crop = run._crop_mask(dkind, gt.shape)
        m = M.compute_official(disp, gt, mask=mask, crop=crop, min_depth=1e-3, max_depth=max_depth)
        if m:
            rows.append(m)
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(samples)}", flush=True)

    avg = M.average(rows)
    res = {"depth_official": avg,
           "meta": {"model": args.model, "data": args.data, "kind": dkind,
                    "n_samples": len(rows), "max_depth": max_depth,
                    "protocol": "OUR metrics.compute_official (copied official code), disparity-space scale+shift",
                    "elapsed_sec": round(time.time() - t0, 1)}}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    print(f"\n=== {tag} on {dkind} (n={len(rows)}, OUR codebase metric) ===")
    print(f"  δ1={avg['delta1']:.3f} δ2={avg['delta2']:.3f} δ3={avg['delta3']:.3f} "
          f"AbsRel={avg['abs_rel']:.3f} RMSE={avg['rmse']:.3f}")
    print(f"saved -> {out_dir/'results.json'}")


if __name__ == "__main__":
    main()
