"""Official HumanSD / Stable-Pose evaluation protocol.

Reports the six numbers from Stable-Pose Table 1:

    DAP   - Distance Average Precision      (pose accuracy)
    CAP   - Cosine-similarity AP            (pose shape, position-invariant)
    PCE   - People Count Error              (multi-person fidelity)
    FID   - Fréchet Inception Distance      (image quality)
    KID   - Kernel Inception Distance       (unbiased FID, more stable n<10K)
    CLIPSIM - CLIP text-image alignment

The pose metrics call out to mmpose's HigherHRNet (HumanSD-trained checkpoint)
and the *vendored* `COCOevalSimilarity` from
`third_party/HumanSD/utils/metrics/coco_similarity.py` — bit-identical to the
code that produced the published baseline rows, so our numbers stack against
Stable-Pose Table 1 directly.

Usage (called from run.py --merge, or standalone):

    python evaluate/eval_official.py \\
        --pred-dir output/qwen_full_humanart/pred \\
        --data $DATA_ROOT \\
        --pose-ckpt $POSE_CKPT \\
        --out output/qwen_full_humanart/results_official.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from _coco_similarity import COCOevalSimilarity                       # noqa: E402

DEFAULT_POSE_CONFIG = (_HERE.parent / "third_party/HumanSD/humansd_data/models/"
    "mmpose/configs/body/2d_kpt_sview_rgb_img/associative_embedding/coco/"
    "higherhrnet_w48_coco_512x512_udp.py")


# ============================================================================
# Pose-extraction wrapper (HigherHRNet via mmpose 0.29.x)
# ============================================================================

class PoseEstimator:
    """Bottom-up multi-person pose detector.

    Install:  pip install mmcv-full==1.7.0 mmpose==0.29.0
    Default checkpoint: higherhrnet_w48_humanart_512x512_udp.pth (HumanSD).
    """

    def __init__(self, config_file: str, checkpoint_file: str,
                 device: str = "cuda:0", pose_nms_thr: float = 1.0):
        from mmpose.apis import init_pose_model
        from mmpose.apis import inference_bottom_up_pose_model
        self._infer = inference_bottom_up_pose_model
        self.model = init_pose_model(config_file, checkpoint_file, device=device)
        self.model.eval()
        self.pose_nms_thr = pose_nms_thr

    def __call__(self, image_uint8_rgb: np.ndarray) -> list[dict]:
        import torch
        with torch.no_grad():
            poses, _ = self._infer(self.model, image_uint8_rgb,
                                   pose_nms_thr=self.pose_nms_thr)
        return poses


# ============================================================================
# Streaming aggregators (compute final metrics in one shot at the end)
# ============================================================================

@dataclass
class PoseAggregator:
    """Mirrors HumanSD `PoseMetrics.compute()` exactly, but accumulates GT/DT
    across the full eval set (rather than per-batch) so we can run the whole
    4,750-sample COCOeval once."""
    tmp_dir: str | Path = "/tmp/pose_eval"
    estimator: PoseEstimator | None = None

    _gt_anns: list[dict] = field(default_factory=list)
    _gt_imgs: list[dict] = field(default_factory=list)
    _dt_anns: list[dict] = field(default_factory=list)
    _next_id: int = 0

    def update(self, image_id: int, gt_kpts: np.ndarray,
               pred_img: np.ndarray, orig_hw: tuple[int, int] | None = None) -> None:
        h, w = pred_img.shape[:2]
        # Rescale GT keypoints from original image coords to pred (512x512) coords —
        # HigherHRNet detects on `pred_img`, so DT keypoints are in pred coords.
        # Without this OKS bbox area + keypoint threshold sigmas are meaningless
        # and AP collapses to ~0.
        if orig_hw is not None:
            oh, ow = orig_hw
            sx, sy = w / float(ow), h / float(oh)
            gt_kpts = gt_kpts.copy()
            gt_kpts[..., 0] *= sx
            gt_kpts[..., 1] *= sy
        self._gt_imgs.append({"id": image_id, "file_name": "n/a",
                              "height": h, "width": w})
        for person in gt_kpts:
            n_kp = int(np.sum(person[:, 0] > 0))
            if n_kp == 0:
                continue
            xs, ys = person[:, 0], person[:, 1]
            x0, y0 = float(xs.min()), float(ys.min())
            bw = float(xs.max() - xs.min())
            bh = float(ys.max() - ys.min())
            self._gt_anns.append({
                "image_id": image_id, "category_id": 1,
                "id": self._next_id, "iscrowd": 0,
                "num_keypoints": n_kp,
                "keypoints": person.reshape(-1).tolist(),
                "bbox": [x0, y0, bw, bh],
                "area": bw * bh,
            })
            self._next_id += 1
        if self.estimator is None:
            return
        for p in self.estimator(pred_img):
            self._dt_anns.append({
                "image_id": image_id, "category_id": 1,
                "keypoints": p["keypoints"].reshape(-1).tolist(),
                "score": float(p["score"]),
            })

    batch_size: int = 0  # 0 = single global COCOeval; >0 = per-batch COCOeval averaged

    def compute(self) -> dict:
        if self.batch_size and self.batch_size > 0:
            return self._compute_batched(self.batch_size)
        return self._compute_global(self._gt_imgs, self._gt_anns, self._dt_anns,
                                     tmp=Path(self.tmp_dir))

    def _compute_global(self, gt_imgs, gt_anns, dt_anns, tmp: Path) -> dict:
        """Original path: single COCOeval over the whole eval set."""
        from xtcocotools.coco import COCO
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "gt.json").write_text(json.dumps({
            "images": gt_imgs,
            "annotations": gt_anns,
            "categories": [{"id": 1, "name": "person"}]}))
        (tmp / "dt.json").write_text(json.dumps(dt_anns))

        gt_coco = COCO(str(tmp / "gt.json"))
        if not dt_anns:
            return {"DAP": 0.0, "CAP": 0.0, "PCE": 1.0}
        dt_coco = gt_coco.loadRes(str(tmp / "dt.json"))

        ev = COCOevalSimilarity(gt_coco, dt_coco, "keypoints")
        ev.params.useSegm = None
        ev.evaluate(); ev.accumulate(); ev.summarize()
        ev.evaluateSimilarity(); ev.accumulateSimilarity(); ev.summarizeSimilarity()

        diffs = [abs(len(gt_coco.imgToAnns.get(im["id"], [])) -
                     len(dt_coco.imgToAnns.get(im["id"], [])))
                 for im in gt_imgs]
        return {
            "DAP": float(ev.stats[0]) * 100.0,
            "CAP": float(ev.statsSimilarity[0]) * 100.0,
            "PCE": float(np.mean(diffs)) if diffs else 0.0,
        }

    def _compute_batched(self, batch_size: int) -> dict:
        """HumanSD-style: run COCOeval per batch of `batch_size` images,
        average DAP/CAP across batches. PCE is a per-image quantity — always
        averaged over the full eval set regardless of batching."""
        tmp = Path(self.tmp_dir); tmp.mkdir(parents=True, exist_ok=True)
        img_ids_in_order = [im["id"] for im in self._gt_imgs]
        gt_by_img: dict[int, list[dict]] = {i: [] for i in img_ids_in_order}
        for a in self._gt_anns:
            gt_by_img.setdefault(a["image_id"], []).append(a)
        dt_by_img: dict[int, list[dict]] = {}
        for a in self._dt_anns:
            dt_by_img.setdefault(a["image_id"], []).append(a)

        dap_vals: list[float] = []
        cap_vals: list[float] = []
        diffs_all: list[int] = []

        from tqdm.auto import tqdm
        n_batches = (len(img_ids_in_order) + batch_size - 1) // batch_size
        for b in tqdm(range(n_batches), desc=f"pose per-batch (bs={batch_size})"):
            ids = img_ids_in_order[b * batch_size : (b + 1) * batch_size]
            imgs_b = [im for im in self._gt_imgs if im["id"] in set(ids)]
            gt_b = [a for i in ids for a in gt_by_img.get(i, [])]
            dt_b = [a for i in ids for a in dt_by_img.get(i, [])]
            diffs_all.extend(
                abs(len(gt_by_img.get(i, [])) - len(dt_by_img.get(i, [])))
                for i in ids
            )
            if not gt_b or not dt_b:
                # An image with GT but no DT contributes 0 recall → AP ~ 0 for
                # that batch; matches upstream behaviour when a batch has no
                # detections.
                dap_vals.append(0.0); cap_vals.append(0.0)
                continue
            metrics_b = self._compute_global(imgs_b, gt_b, dt_b,
                                             tmp=tmp / f"b{b:05d}")
            dap_vals.append(metrics_b["DAP"])
            cap_vals.append(metrics_b["CAP"])
        return {
            "DAP": float(np.mean(dap_vals)) if dap_vals else 0.0,
            "CAP": float(np.mean(cap_vals)) if cap_vals else 0.0,
            "PCE": float(np.mean(diffs_all)) if diffs_all else 0.0,
        }


class QualityAggregator:
    """FID + KID via torchmetrics. Matches HumanSD `metrics.yaml`:
    Inception feature=64, KID subset=1000, ImageNet normalisation."""

    def __init__(self, real_image_paths: list[str | Path], device: str = "cuda",
                 feature: int = 64, kid_subset_size: int = 1000):
        import torch
        import torchvision.transforms as TF
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        from tqdm.auto import tqdm
        self.device = device
        self._tx = TF.Compose([
            TF.Resize(299), TF.CenterCrop(299), TF.ToTensor(),
            TF.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.fid = FrechetInceptionDistance(feature=feature, normalize=True).to(device)
        self.kid = KernelInceptionDistance(subset_size=kid_subset_size, normalize=True).to(device)
        batch = []
        for p in tqdm(real_image_paths, desc="FID real features"):
            batch.append(self._tx(Image.open(p).convert("RGB")).unsqueeze(0))
            if len(batch) >= 32:
                b = torch.concat(batch).to(device)
                self.fid.update(b, real=True); self.kid.update(b, real=True); batch = []
        if batch:
            b = torch.concat(batch).to(device)
            self.fid.update(b, real=True); self.kid.update(b, real=True)

    def update(self, pred_uint8_rgb: np.ndarray) -> None:
        import torch
        x = self._tx(Image.fromarray(pred_uint8_rgb)).unsqueeze(0).to(self.device)
        self.fid.update(x, real=False); self.kid.update(x, real=False)

    def compute(self) -> dict:
        out = {"FID": float(self.fid.compute().item())}
        try:
            kid_mean, _ = self.kid.compute()
            out["KID"] = float(kid_mean.item())
        except Exception:
            out["KID"] = float("nan")
        return out


class CLIPAggregator:
    """CLIPSIM via torchmetrics, model = openai/clip-vit-base-patch16
    (matches HumanSD metrics.yaml)."""

    def __init__(self, device: str = "cuda",
                 model_name: str = "openai/clip-vit-base-patch16"):
        from torchmetrics.multimodal import CLIPScore
        self.device = device
        self.clip = CLIPScore(model_name_or_path=model_name).to(device)

    def update(self, pred_uint8_rgb: np.ndarray, prompt: str) -> None:
        import torch
        x = torch.from_numpy(pred_uint8_rgb).permute(2, 0, 1).to(self.device)
        self.clip.update(x, [prompt])

    def compute(self) -> dict:
        return {"CLIPSIM": float(self.clip.compute().item())}


# ============================================================================
# CLI: run all metrics on a pred-dir, write results_official.json
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True,
                    help="dir of <image_id>.png predictions")
    ap.add_argument("--data",     required=True, help="Human-Art DATA_ROOT")
    ap.add_argument("--pose-ckpt", required=True,
                    help="higherhrnet_w48_humanart_512x512_udp.pth path")
    ap.add_argument("--pose-config", default=str(DEFAULT_POSE_CONFIG),
                    help="mmpose config (HumanSD's HigherHRNet)")
    ap.add_argument("--out", required=True, help="output results_official.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0,
                    help="0 = full 4,750; >0 truncates for smoke")
    ap.add_argument("--match-pred", action="store_true",
                    help="restrict eval to samples that already have a pred file — "
                         "for stratified / partial runs")
    ap.add_argument("--skip-pose", action="store_true")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--skip-clip",  action="store_true")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="0 = single global COCOeval (original behaviour); "
                         ">0 = HumanSD-style per-batch AP averaged across batches")
    args = ap.parse_args()

    sys.path.insert(0, str(_HERE))
    from data import discover

    samples = discover(args.data)
    if args.limit > 0:
        samples = samples[:args.limit]
    if args.match_pred:
        # subset to samples that have a pred file — for partial / stratified runs
        pred_ids = {p.stem for p in Path(args.pred_dir).glob("*.png")}
        samples = [s for s in samples if s.image_id in pred_ids]
        print(f"[eval_official] --match-pred kept {len(samples)} samples")

    pose = None
    if not args.skip_pose:
        est = PoseEstimator(args.pose_config, args.pose_ckpt, device=args.device)
        pose = PoseAggregator(tmp_dir=f"/tmp/pose_eval_{Path(args.pred_dir).parent.name}",
                              estimator=est, batch_size=args.batch_size)

    qual = None
    if not args.skip_quality:
        qual = QualityAggregator([s.img_path for s in samples], device=args.device)

    clip = CLIPAggregator(device=args.device) if not args.skip_clip else None

    pred_dir = Path(args.pred_dir)
    from tqdm.auto import tqdm
    t0 = time.time(); missing = 0
    for idx, s in enumerate(tqdm(samples, desc="eval_official")):
        p = pred_dir / f"{s.image_id}.png"
        if not p.exists():
            missing += 1; continue
        img = np.array(Image.open(p).convert("RGB"))
        kpts = s.load_keypoints()
        orig = Image.open(s.img_path); orig_hw = (orig.height, orig.width); orig.close()
        if pose:  pose.update(idx, kpts, img, orig_hw)
        if qual:  qual.update(img)
        if clip:  clip.update(img, s.prompt)

    elapsed = (time.time() - t0) / 60.0
    res = {"n_eval": len(samples) - missing, "missing": missing,
           "elapsed_minutes": round(elapsed, 2),
           "protocol": "HumanSD/Stable-Pose Table-1 (DAP/CAP/PCE/FID/KID/CLIPSIM)"}
    for agg in (pose, qual, clip):
        if agg is not None:
            res.update(agg.compute())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
