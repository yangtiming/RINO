"""Human-Art validation set loader.

Layout (the Human-Art download from
https://idea-research.github.io/HumanArt/):

    $DATA_ROOT/images/<scenario>/<image>.jpg
    $DATA_ROOT/pose/<scenario>/<image>.npz

Each .npz contains `arr_0`, a list of person-dicts with key "keypoints" of
shape (17, 3) in COCO order — (x, y, conf).

The val split (19 scenarios × 250 = 4,750 samples) is the one bundled in
the Stable-Pose repo at `third_party/StablePose/val_jsons/<scenario>.json`,
which we use verbatim so our numbers slot directly into Stable-Pose Table 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
VAL_JSON_DIR = _HERE.parent / "third_party/StablePose/val_jsons"

SCENARIOS = [
    "acrobatics", "cartoon", "cosplay", "dance", "digital_art", "drama",
    "garage_kits", "ink_painting", "kids_drawing", "movie", "mural",
    "oil_painting", "relief", "sculpture", "shadow_play", "sketch",
    "stained_glass", "ukiyoe", "watercolor",
]


@dataclass
class Sample:
    image_id: str
    scenario: str
    img_path: Path           # absolute path to JPG
    pose_path: Path          # absolute path to NPZ
    prompt: str

    def load_image(self) -> Image.Image:
        return Image.open(self.img_path).convert("RGB")

    def load_keypoints(self) -> np.ndarray:
        """Returns (N_persons, 17, 3) in (x, y, conf) order.

        Handles two on-disk formats:
        - plain float32 array of shape (N_persons, 17, 3)  — current
        - legacy object array of dicts with 'keypoints' field  — older extractions
        """
        raw = np.load(self.pose_path, allow_pickle=True)["arr_0"]
        if raw.dtype != object:
            return raw.astype(np.float32).reshape(-1, 17, 3)
        persons = [p["keypoints"] for p in raw if "keypoints" in p]
        if not persons:
            return np.zeros((0, 17, 3), dtype=np.float32)
        return np.stack(persons).astype(np.float32)


def discover(data_root: str | Path,
             scenarios: list[str] | None = None) -> list[Sample]:
    """Enumerate the full 4,750-sample Human-Art validation split."""
    root = Path(data_root).resolve()
    out: list[Sample] = []
    for scn in (scenarios or SCENARIOS):
        meta = json.loads((VAL_JSON_DIR / f"{scn}.json").read_text())
        for image_id, entry in meta.items():
            out.append(Sample(
                image_id=image_id,
                scenario=scn,
                img_path=root / entry["img_path"],
                pose_path=root / entry["pose_path"],
                prompt=entry["prompt"],
            ))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="Human-Art root (contains images/ and pose/)")
    ap.add_argument("--check", action="store_true",
                    help="verify every image + pose file resolves")
    args = ap.parse_args()

    samples = discover(args.data)
    print(f"[humanart] {len(samples)} samples across {len(SCENARIOS)} scenarios")
    if args.check:
        miss_img = sum(1 for s in samples if not s.img_path.exists())
        miss_pose = sum(1 for s in samples if not s.pose_path.exists())
        print(f"[humanart] missing images = {miss_img}, missing pose = {miss_pose}")
