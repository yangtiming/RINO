"""Official COCO keypoint OKS-AP for the supervised baselines (validation).

Reproduces the *published* protocol (full val2017, pycocotools COCOeval) so our
baseline implementations can be checked against the literature — the pose
analogue of "DSINE reproduces its NYU number". This is SEPARATE from the
single-person-crop mean-OKS in run_baseline.py.

  - keypointrcnn / yolo: end-to-end detectors -> run on full images, keep every
    detected person (kpts + det score). Compare to published ~65 / ~58.6 AP.
  - vitpose: top-down -> run on the GT person boxes (the "GT bbox" protocol),
    one result per GT instance. Compare to ViTPose-base (~76-78 GT-bbox / 75.8 det).

    python eval_official_ap.py --backend keypointrcnn --data $COCO -o out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def kprcnn_detect(device):
    from torchvision.models.detection import (keypointrcnn_resnet50_fpn,
                                              KeypointRCNN_ResNet50_FPN_Weights)
    from torchvision.transforms.functional import to_tensor
    m = keypointrcnn_resnet50_fpn(
        weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).eval().to(device)

    def run(img, _boxes):                                # full-image detector
        with torch.no_grad():
            o = m([to_tensor(img).to(device)])[0]
        out = []
        for kp, sc in zip(o["keypoints"].cpu().numpy(), o["scores"].cpu().numpy()):
            k = kp.copy(); k[:, 2] = 1
            out.append((k.reshape(-1).tolist(), float(sc)))
        return out
    return run


def yolo_detect(device, weights="yolo11m-pose.pt"):
    from ultralytics import YOLO
    m = YOLO(weights)

    def run(img, _boxes):
        r = m(img, verbose=False, device=device)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return []
        xy = r.keypoints.xy.cpu().numpy()
        conf = (r.boxes.conf.cpu().numpy() if r.boxes is not None
                else np.ones(len(xy)))
        out = []
        for i in range(len(xy)):
            k = np.concatenate([xy[i], np.ones((17, 1))], 1)
            out.append((k.reshape(-1).tolist(), float(conf[i])))
        return out
    return run


def vitpose_topdown(device, model="usyd-community/vitpose-base-simple"):
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    proc = AutoProcessor.from_pretrained(model)
    m = VitPoseForPoseEstimation.from_pretrained(model).eval().to(device)

    def run(img, boxes):                                 # boxes = GT person xywh
        if not boxes:
            return []
        b = [[list(map(float, x)) for x in boxes]]       # [[ [x,y,w,h], ... ]]
        inp = proc(img, boxes=b, return_tensors="pt").to(device)
        with torch.no_grad():
            out = m(**inp)
        res = proc.post_process_pose_estimation(out, boxes=b)[0]
        out_list = []
        for r in res:
            kp = r["keypoints"].cpu().numpy()
            sc = float(r["scores"].mean()) if "scores" in r else 1.0
            k = np.concatenate([kp, np.ones((17, 1))], 1)
            out_list.append((k.reshape(-1).tolist(), sc))
        return out_list
    return run


BUILDERS = {"keypointrcnn": kprcnn_detect, "yolo": yolo_detect, "vitpose": vitpose_topdown}
TOPDOWN = {"vitpose"}            # needs GT boxes; others are full-image detectors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=list(BUILDERS))
    ap.add_argument("--data", required=True, help="COCO root (val2017/ + annotations/)")
    ap.add_argument("--output", "-o", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    kw = {"weights": args.weights} if (args.backend == "yolo" and args.weights) else {}
    run = BUILDERS[args.backend](device, **kw)

    root = Path(args.data)
    ann = root / "annotations" / "person_keypoints_val2017.json"
    coco = COCO(str(ann))
    img_ids = sorted(coco.getImgIds(catIds=coco.getCatIds(catNms=["person"])))
    if args.max_images:
        img_ids = img_ids[:args.max_images]

    from tqdm.auto import tqdm
    results = []
    for iid in tqdm(img_ids, desc=args.backend):
        info = coco.loadImgs(iid)[0]
        img = Image.open(root / "val2017" / info["file_name"]).convert("RGB")
        boxes = []
        if args.backend in TOPDOWN:
            for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)):
                if a.get("num_keypoints", 0) > 0:
                    boxes.append(a["bbox"])              # xywh
        for kpts, score in run(img, boxes):
            results.append({"image_id": iid, "category_id": 1,
                            "keypoints": kpts, "score": score})

    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results))
    if not results:
        print("no detections"); return
    dt = coco.loadRes(str(out))
    ev = COCOeval(coco, dt, "keypoints")
    if args.max_images:
        ev.params.imgIds = img_ids
    ev.evaluate(); ev.accumulate(); ev.summarize()
    ap_stats = {"AP": ev.stats[0], "AP50": ev.stats[1], "AP75": ev.stats[2],
                "AP_M": ev.stats[3], "AP_L": ev.stats[4], "AR": ev.stats[5]}
    (out.parent / f"ap_{args.backend}.json").write_text(json.dumps(ap_stats, indent=2))
    print(f"\n{args.backend} official COCO keypoint AP = {ev.stats[0]*100:.1f}")


if __name__ == "__main__":
    main()
