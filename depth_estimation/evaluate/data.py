"""Depth dataset loaders.

Three layouts are auto-detected:

    NYUv2 (flat):   <root>/images/*.png  +  <root>/depth/<stem>.npy
    DIODE (nested): <root>/scene_*/scan_*/<stem>.png
                    + <stem>_depth.npy  + <stem>_depth_mask.npy
    KITTI:          <root>/image/<...>_sync_image_<...>.png
                    + <root>/groundtruth_depth/<...>_sync_groundtruth_depth_<...>.png
                    (uint16 PNG, depth_metres = value / 256, 0 = invalid)

Each sample is ``{"image": Path, "depth": Path, "depth_mask": Path|None}``.
Depth stored as ``.npy`` is loaded directly; ``.png`` is decoded as KITTI uint16.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _scan_nyuv2(root: Path) -> list[dict]:
    img_dir = root / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"expected {img_dir} for NYUv2 layout")
    samples = []
    for img in sorted(img_dir.glob("*.png")):
        depth = root / "depth" / f"{img.stem}.npy"
        if depth.exists():
            samples.append({"image": img, "depth": depth, "depth_mask": None})
    return samples


def _scan_diode(root: Path) -> list[dict]:
    samples = []
    for scene in sorted(root.glob("scene_*")):
        for scan in sorted(scene.glob("scan_*")):
            for img in sorted(scan.glob("*.png")):
                depth = scan / f"{img.stem}_depth.npy"
                if not depth.exists():
                    continue
                mask = scan / f"{img.stem}_depth_mask.npy"
                samples.append({
                    "image": img,
                    "depth": depth,
                    "depth_mask": mask if mask.exists() else None,
                })
    return samples


def _scan_kitti(root: Path) -> list[dict]:
    """KITTI depth-selection layout: image/ paired with groundtruth_depth/."""
    img_dir, gt_dir = root / "image", root / "groundtruth_depth"
    samples = []
    for img in sorted(img_dir.glob("*.png")):
        gt = gt_dir / img.name.replace("_sync_image_", "_sync_groundtruth_depth_")
        if gt.exists():
            samples.append({"image": img, "depth": gt, "depth_mask": None})
    return samples


def _scan_kitti_eigen(root: Path) -> list[dict]:
    """KITTI Eigen-652 packaged layout: images/<i>_condition.png + depth_float32_h5/<i>.h5."""
    img_dir, gt_dir = root / "images", root / "depth_float32_h5"
    samples = []
    for img in sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem.split("_")[0])):
        idx = img.stem.split("_")[0]
        gt = gt_dir / f"{idx}.h5"
        if gt.exists():
            samples.append({"image": img, "depth": gt, "depth_mask": None})
    return samples


def discover(root: str | Path) -> list[dict]:
    """Return samples, auto-detecting NYUv2 / DIODE / KITTI from the directory tree."""
    root = Path(root)
    if (root / "images").is_dir() and (root / "depth_float32_h5").is_dir():
        return _scan_kitti_eigen(root)
    if (root / "image").is_dir() and (root / "groundtruth_depth").is_dir():
        return _scan_kitti(root)
    is_diode = any(p.is_dir() and p.name.startswith("scene_") for p in root.iterdir())
    return _scan_diode(root) if is_diode else _scan_nyuv2(root)


def kind(root: str | Path) -> str:
    """Dataset family: 'kitti_eigen' | 'kitti' | 'diode' | 'ibims' | 'nyuv2'."""
    root = Path(root)
    if (root / "ibims.marker").exists():
        return "ibims"
    if (root / "images").is_dir() and (root / "depth_float32_h5").is_dir():
        return "kitti_eigen"
    if (root / "image").is_dir() and (root / "groundtruth_depth").is_dir():
        return "kitti"
    if any(p.is_dir() and p.name.startswith("scene_") for p in root.iterdir()):
        return "diode"
    return "nyuv2"


def load(sample: dict) -> tuple[Image.Image, np.ndarray, np.ndarray | None]:
    """Load (RGB image, depth (H,W) in metres, valid-mask (H,W) bool|None)."""
    image = Image.open(sample["image"]).convert("RGB")

    dp = Path(sample["depth"])
    if dp.suffix == ".png":                       # KITTI uint16: metres = value / 256
        depth = np.asarray(Image.open(dp), dtype=np.float32) / 256.0
        mask = depth > 0                          # 0 = no LiDAR return
        return image, depth, mask
    if dp.suffix == ".h5":                         # KITTI Eigen-652: float32 metres
        import h5py
        with h5py.File(dp, "r") as f:
            depth = f["depth"][:].astype(np.float32)
        mask = depth > 0
        return image, depth, mask

    depth = np.squeeze(np.load(dp).astype(np.float32))
    mask = None
    if sample.get("depth_mask"):
        mask = np.squeeze(np.load(sample["depth_mask"])).astype(bool)
    return image, depth, mask
