"""Supervised 2D-pose baselines through the SAME crops + metric as the editors.

Gives the absolute-PCK upper bound (these detectors output real image
coordinates, so raw PCK@0.05 is the like-for-like number our zero-shot editors
are compared against — analogous to DSINE for normals).

    BACKEND=keypointrcnn python evaluate/run_baseline.py --data $COCO -o output/keypointrcnn_coco
    BACKEND=vitpose      python evaluate/run_baseline.py --data $COCO -o output/vitpose_coco

No install needed: torchvision Keypoint R-CNN and HF ViTPose ship with the env;
weights download to the HOME cache.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec  # noqa: E402
import data  # noqa: E402
import metrics as M  # noqa: E402


def build_keypointrcnn(device):
    from torchvision.models.detection import (keypointrcnn_resnet50_fpn,
                                              KeypointRCNN_ResNet50_FPN_Weights)
    from torchvision.transforms.functional import to_tensor
    m = keypointrcnn_resnet50_fpn(
        weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).eval().to(device)

    def predict(crop):
        with torch.no_grad():
            o = m([to_tensor(crop).to(device)])[0]
        if len(o["keypoints"]) == 0:
            return np.zeros((17, 3), np.float32)
        kp = o["keypoints"][0].cpu().numpy().copy()    # highest-score person
        kp[:, 2] = 1.0
        return kp.astype(np.float32)
    return predict


def build_vitpose(device, model="usyd-community/vitpose-base-simple"):
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    proc = AutoProcessor.from_pretrained(model)
    m = VitPoseForPoseEstimation.from_pretrained(model).eval().to(device)

    def predict(crop):
        W, H = crop.size
        boxes = [[[0, 0, W, H]]]                        # full crop = the bbox
        inp = proc(crop, boxes=boxes, return_tensors="pt").to(device)
        with torch.no_grad():
            out = m(**inp)
        r = proc.post_process_pose_estimation(out, boxes=boxes)[0][0]
        kp = np.zeros((17, 3), np.float32)
        kp[:, :2] = r["keypoints"].cpu().numpy()
        kp[:, 2] = 1.0
        return kp
    return predict


def build_yolo(device, weights="yolo11m-pose.pt"):
    from ultralytics import YOLO
    m = YOLO(weights)

    def predict(crop):
        r = m(crop, verbose=False, device=device)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return np.zeros((17, 3), np.float32)
        kp = np.zeros((17, 3), np.float32)
        kp[:, :2] = r.keypoints.xy[0].cpu().numpy()     # highest-conf person
        kp[:, 2] = 1.0
        return kp
    return predict


BUILDERS = {"keypointrcnn": build_keypointrcnn, "vitpose": build_vitpose,
            "yolo": build_yolo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None, choices=list(BUILDERS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", "-o", required=True)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", default=None, help="YOLO weights path (yolo backend)")
    args = ap.parse_args()
    backend = args.backend or __import__("os").environ.get("BACKEND", "keypointrcnn")

    device = args.device if torch.cuda.is_available() else "cpu"
    kw = {"weights": args.weights} if (backend == "yolo" and args.weights) else {}
    predict = BUILDERS[backend](device, **kw)
    samples = data.discover(args.data)
    if args.max_samples:
        samples = samples[:args.max_samples]
    out = Path(args.output); (out / "pred_samples").mkdir(parents=True, exist_ok=True)

    from tqdm.auto import tqdm
    rows, nstrip, t0 = [], 0, time.time()
    for s in tqdm(samples, desc=backend):
        crop, gt, bbox, _ = data.load(s)
        pred = predict(crop)
        m = M.metrics(pred, gt, bbox)
        if m:
            rows.append(m)
        if nstrip < 5:
            w, h = crop.size
            strip = np.concatenate([np.asarray(crop), codec.encode_pose(gt, (h, w)),
                                    codec.encode_pose(pred, (h, w))], axis=1)
            Image.fromarray(strip).save(out / "pred_samples" / f"{s['id']}_compare.png")
            nstrip += 1
    avg = M.average(rows)
    res = {"pose": avg, "meta": {"model": backend, "backend": backend, "data": "coco",
                                 "split": "val2017", "n_samples": len(rows),
                                 "elapsed_sec": round(time.time() - t0, 1)}}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(f"{backend} n={len(rows)}: raw@0.05={avg['pck@0.05']:.3f} "
          f"@0.1={avg['pck@0.1']:.3f} @0.2={avg['pck@0.2']:.3f} "
          f"PA@0.05={avg['pa_pck@0.05']:.3f} OKS={avg['oks_mean']:.3f}")


if __name__ == "__main__":
    main()
