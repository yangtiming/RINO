"""Prompt building + decoding of the model's RGB output into a panoptic ``enc``
map. Dataset-agnostic — all per-class definitions come from a :class:`Palette`.

Single-pass method (one ``(image, prompt) -> image`` editor call per image):

* a *semantic* pass paints each present class a flat colour; decoded by nearest
  requested colour into a per-pixel class map.

* that class map -> panoptic segments: each *stuff* class becomes one segment;
  each *thing* class is split into one segment per connected component.

Only classes present in the GT are listed in the prompt (oracle class list — the
standard zero-shot protocol), each assigned a colour by ``palette.assign`` (a
fixed per-class colour for Cityscapes, a per-image pool colour for ADE / COCO).
Output everywhere is the canonical ``enc`` map: ``0`` for background/void,
``(train_id + 1) * 1000 + idx`` per segment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from palette import IGNORE, Palette

_HERE = Path(__file__).resolve().parent
_SEM_TEMPLATE = (_HERE / "prompt.txt").read_text(encoding="utf-8").strip()

_ENC_DIV = 1000
_MIN_AREA = 64  # drop thing components smaller than this many pixels


# --------------------------------------------------------------------------- #
# prompt
# --------------------------------------------------------------------------- #
def present_classes(gt_enc: np.ndarray) -> list[int]:
    """Train ids present in the GT enc map (excluding void), sorted."""
    vals = np.unique(gt_enc)
    return sorted({int(v) // _ENC_DIV - 1 for v in vals if v > 0})


def build_prompt(pal: Palette, assigned: list[tuple[int, str, tuple]]) -> str:
    """Name each present class and its flat colour, split into stuff vs things so
    the prompt states which classes are background regions and which are
    countable objects to keep as separate instances."""
    stuff = [f"the {pal.classes[t]} {name}" for t, name, _ in assigned
             if t in pal.stuff_train_ids]
    things = [f"the {pal.classes[t]} {name}" for t, name, _ in assigned
              if t in pal.thing_train_ids]
    return (_SEM_TEMPLATE
            .replace("{stuff_list}", ", ".join(stuff) if stuff else "none")
            .replace("{things_list}", ", ".join(things) if things else "none"))


# --------------------------------------------------------------------------- #
# semantic decode (nearest requested colour -> train-id map)
# --------------------------------------------------------------------------- #
def decode_semantic(image: Image.Image, hw: tuple[int, int],
                    assigned: list[tuple[int, str, tuple]]) -> np.ndarray:
    h, w = hw
    rgb = np.asarray(
        image.convert("RGB").resize((w, h), Image.NEAREST), dtype=np.float32
    )
    colours = np.array([c[2] for c in assigned] + [(0, 0, 0)], dtype=np.float32)
    dist = np.linalg.norm(rgb[:, :, None, :] - colours[None, None, :, :], axis=-1)
    nearest = np.argmin(dist, axis=-1)
    out = np.full((h, w), IGNORE, dtype=np.int32)
    for slot, (t, _, _) in enumerate(assigned):
        out[nearest == slot] = t
    return out


# --------------------------------------------------------------------------- #
# class map -> panoptic enc map
# --------------------------------------------------------------------------- #
def _add_segments(enc, counter, mask, train_id):
    """Stuff: one segment for the whole mask. Returns updated counter."""
    if mask.any():
        enc[mask] = (train_id + 1) * _ENC_DIV + counter[train_id]
        counter[train_id] += 1
    return counter


def _split_components(enc, counter, mask, train_id):
    """Things: one segment per connected component (min-area filtered)."""
    lab, n = ndimage.label(mask)
    for k in range(1, n + 1):
        comp = lab == k
        if int(comp.sum()) < _MIN_AREA:
            continue
        enc[comp] = (train_id + 1) * _ENC_DIV + counter[train_id]
        counter[train_id] += 1
    return counter


def panoptic_from_semantic(pal: Palette, seg_map: np.ndarray) -> np.ndarray:
    """Class map -> enc map: stuff one segment/class; things split by component."""
    enc = np.zeros(seg_map.shape, dtype=np.int32)
    counter = [0] * len(pal.classes)
    for t in pal.stuff_train_ids:
        counter = _add_segments(enc, counter, seg_map == t, t)
    for t in pal.thing_train_ids:
        counter = _split_components(enc, counter, seg_map == t, t)
    return enc
