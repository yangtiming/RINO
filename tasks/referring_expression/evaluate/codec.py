"""Referring-expression prompt + binary mask decoder.

Protocol: the editor is asked to paint the single referred object pure
white over a pure black background. We then threshold ``max(R,G,B) > v_thr``
to recover the foreground, optionally open it to break thin halos, and
take the **largest connected component** as the predicted mask. The
prediction's bbox is the tight axis-aligned box of that mask.

One generation -> one ``(mask, bbox, score)`` (referring expressions name
exactly one object).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label as cc_label

_PROMPT_TEMPLATE = (Path(__file__).resolve().parent / "prompt.txt").read_text(
    encoding="utf-8"
).strip()


def build_prompt(expression: str, template: str | None = None) -> str:
    """Plug the referring expression into the editor prompt template.

    Pass ``template`` to override the on-disk ``prompt.txt`` (used by prompt
    exploration). It must contain the literal substring ``{expression}``.
    """
    t = template if template is not None else _PROMPT_TEMPLATE
    return t.replace("{expression}", expression.strip())


def _bbox_of(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def decode_diff(
    original: Image.Image, edited: Image.Image, hw: tuple[int, int], *,
    thr_l1: int = 40, erosion_iters: int = 1, dilation_iters: int = 1,
    min_area: int = 50,
) -> tuple[np.ndarray, tuple[int, int, int, int], float] | None:
    """Edit-then-diff decoder.

    The editor is prompted to modify only the referent (paint it a colour,
    remove it, etc.). We threshold per-pixel L∞ RGB diff between the source
    image and the editor's output to recover the changed region, then take
    the largest connected component as the mask.

    Both images are resampled to ``(h_out, w_out)`` with NEAREST so the diff
    is computed at GT resolution.
    """
    h_out, w_out = hw
    a = np.asarray(
        original.convert("RGB").resize((w_out, h_out), Image.NEAREST),
        dtype=np.int32,
    )
    b = np.asarray(
        edited.convert("RGB").resize((w_out, h_out), Image.NEAREST),
        dtype=np.int32,
    )
    diff = np.abs(a - b).max(axis=-1)
    fg = diff > thr_l1
    if not fg.any():
        return None

    work = fg
    if erosion_iters > 0:
        work = binary_erosion(work, iterations=erosion_iters)
        if not work.any():
            work = fg

    lbl, n = cc_label(work)
    if n == 0:
        return None
    areas = np.bincount(lbl.ravel())
    areas[0] = 0
    best = int(areas.argmax())
    if areas[best] < min_area:
        return None
    mask = lbl == best
    if dilation_iters > 0:
        mask = binary_dilation(mask, iterations=dilation_iters)
    area = int(mask.sum())
    bb = _bbox_of(mask)
    if bb is None:
        return None
    return mask, bb, float(np.log1p(area))


def decode(
    image: Image.Image, hw: tuple[int, int], *,
    v_thr: int = 128, erosion_iters: int = 1, dilation_iters: int = 1,
    min_area: int = 50,
) -> tuple[np.ndarray, tuple[int, int, int, int], float] | None:
    """Binary threshold -> open -> largest CC -> (mask, bbox, score).

    Returns ``None`` if no white region survives the area filter (counts as
    a missed prediction). Score is ``log1p(area)`` for downstream ranking.
    """
    h_out, w_out = hw
    arr = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    fg = arr.max(axis=-1) > v_thr
    if not fg.any():
        return None

    work = fg
    if erosion_iters > 0:
        work = binary_erosion(work, iterations=erosion_iters)
        if not work.any():
            # Erosion ate the whole mask — fall back to the un-eroded fg so
            # tiny but valid predictions still register.
            work = fg

    lbl, n = cc_label(work)
    if n == 0:
        return None
    areas = np.bincount(lbl.ravel())
    areas[0] = 0  # ignore background label
    best = int(areas.argmax())
    if areas[best] < min_area:
        return None
    mask = lbl == best
    if dilation_iters > 0:
        mask = binary_dilation(mask, iterations=dilation_iters)
    area = int(mask.sum())
    bb = _bbox_of(mask)
    if bb is None:
        return None
    return mask, bb, float(np.log1p(area))
