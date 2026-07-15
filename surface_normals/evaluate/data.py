"""Surface-normal dataset loaders.

Two layouts are auto-detected:

    NYUv2 (flat):   <root>/images/*.png
                    + <root>/normals/<stem>.npy        (3,H,W) or (H,W,3)
                    + <root>/normals_mask/<stem>.npy   (H,W) bool (optional)

    DIODE (nested): <root>/scene_*/scan_*/<stem>.png
                    + <stem>_normal.npy                (H,W,3), invalid = (0,0,0)

DIODE normals ship no separate mask — invalid pixels are the zero vector, which
the codec's unit-normalisation flags as invalid (length 0). Sample dict:
``{"image": Path, "normals": Path, "normals_mask": Path|None}``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _scan_nyuv2(root: Path) -> list[dict]:
    img_dir = root / "images"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"expected {img_dir} (NYUv2 layout)")
    samples = []
    for img in sorted(img_dir.glob("*.png")):
        normals = root / "normals" / f"{img.stem}.npy"
        if not normals.exists():
            continue
        mask = root / "normals_mask" / f"{img.stem}.npy"
        samples.append({
            "image": img,
            "normals": normals,
            "normals_mask": mask if mask.exists() else None,
        })
    return samples


def _scan_diode(root: Path) -> list[dict]:
    samples = []
    for scene in sorted(root.glob("scene_*")):
        for scan in sorted(scene.glob("scan_*")):
            for img in sorted(scan.glob("*.png")):
                normals = scan / f"{img.stem}_normal.npy"
                if normals.exists():
                    samples.append({
                        "image": img,
                        "normals": normals,
                        "normals_mask": None,  # invalid encoded as (0,0,0)
                    })
    return samples


def discover(root: str | Path) -> list[dict]:
    """Return samples, auto-detecting NYUv2 vs DIODE from the directory tree."""
    root = Path(root)
    is_diode = any(p.is_dir() and p.name.startswith("scene_") for p in root.iterdir())
    return _scan_diode(root) if is_diode else _scan_nyuv2(root)


def load(sample: dict) -> tuple[Image.Image, np.ndarray, np.ndarray | None]:
    image = Image.open(sample["image"]).convert("RGB")
    normals = np.load(sample["normals"]).astype(np.float32)
    mask = None
    if sample.get("normals_mask"):
        mask = np.load(sample["normals_mask"]).astype(bool)
    return image, normals, mask
