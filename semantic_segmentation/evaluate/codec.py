"""Build the per-image prompt and decode the coloured output into train ids.

Only classes actually present in the GT are listed (oracle class list — the
standard zero-shot segmentation protocol), so the model isn't penalised for
classes it was never asked to draw. Decoding assigns each pixel to the nearest
requested colour, with a black "background" sink for everything else.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from color import rgb_to_lab
from palette import CLASSES, IGNORE, PROMPT_COLOURS

_DEFAULT_PROMPT = Path(__file__).resolve().parent / "prompt.txt"
_PROMPT_TEMPLATE = _DEFAULT_PROMPT.read_text(encoding="utf-8").strip()


def set_prompt_template(path: str | Path) -> None:
    """Load a prompt template file (must contain ``{class_color_list}``)."""
    global _PROMPT_TEMPLATE
    _PROMPT_TEMPLATE = Path(path).read_text(encoding="utf-8").strip()


def reset_prompt_template() -> None:
    set_prompt_template(_DEFAULT_PROMPT)


def present_classes(gt_train: np.ndarray) -> list[int]:
    """Train ids present in the GT (excluding IGNORE), sorted."""
    return sorted(set(gt_train.ravel().tolist()) - {IGNORE})


def build_prompt(present: list[int]) -> str:
    parts = [f"the {CLASSES[t]} {PROMPT_COLOURS[t][0]}" for t in present]
    return _PROMPT_TEMPLATE.replace("{class_color_list}", ", ".join(parts))


def _pixel_features(rgb: np.ndarray, decode_mode: str) -> np.ndarray:
    if decode_mode in ("lab", "lab_adapt"):
        return rgb_to_lab(rgb)
    return rgb


def _assign_nearest(pix_feat: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    dist = np.linalg.norm(pix_feat[:, None, :] - centroids[None, :, :], axis=-1)
    return np.argmin(dist, axis=-1)


def _refine_centroids(
    pix_feat: np.ndarray,
    assign: np.ndarray,
    centroids: np.ndarray,
    *,
    n_class_slots: int,
    min_pixels: int = 32,
) -> np.ndarray:
    """Pull each class centroid toward the median colour of assigned pixels."""
    out = centroids.copy()
    for slot in range(n_class_slots):
        mask = assign == slot
        if int(mask.sum()) < min_pixels:
            continue
        out[slot] = np.median(pix_feat[mask], axis=0)
    return out


def decode(
    image: Image.Image,
    hw: tuple[int, int],
    present: list[int],
    *,
    decode_mode: str = "rgb",
    adapt_iters: int = 2,
) -> np.ndarray:
    """Nearest-colour decode -> (H,W) train-id map (IGNORE for background)."""
    h, w = hw
    rgb = np.asarray(
        image.convert("RGB").resize((w, h), Image.NEAREST), dtype=np.float32
    )
    colours_rgb = np.array(
        [PROMPT_COLOURS[t][1] for t in present] + [(0, 0, 0)],
        dtype=np.float32,
    )
    pix_feat = _pixel_features(rgb.reshape(-1, 3), decode_mode)
    centroids = _pixel_features(colours_rgb, decode_mode)
    assign = _assign_nearest(pix_feat, centroids)

    if decode_mode == "lab_adapt":
        n_class_slots = len(present)
        for _ in range(adapt_iters):
            centroids = _refine_centroids(
                pix_feat, assign, centroids, n_class_slots=n_class_slots
            )
            centroids[-1] = _pixel_features(colours_rgb[-1:], decode_mode)[0]
            assign = _assign_nearest(pix_feat, centroids)

    nearest = assign.reshape(h, w)
    out = np.full((h, w), IGNORE, dtype=np.int32)
    for slot, train_id in enumerate(present):
        out[nearest == slot] = train_id
    return out
