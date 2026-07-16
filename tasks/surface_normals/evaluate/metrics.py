"""Surface-normal metrics + axis-convention calibration.

Different (model, dataset) pairs use different normal coordinate systems
(which axis is "up", sign flips, ...). Before scoring we search the 48 valid
conventions (6 axis permutations x 8 sign flips) on a few calibration images
and keep the one with the lowest mean angular error. All images are then scored
under that single convention.
"""

from __future__ import annotations

import itertools

import numpy as np

_PERMS = list(itertools.permutations(range(3)))
_SIGNS = list(itertools.product((1, -1), repeat=3))


def apply_convention(unit: np.ndarray, perm, signs) -> np.ndarray:
    """Reorder channels by ``perm`` then flip by ``signs`` (a (3,) of +-1)."""
    return unit[:, :, list(perm)] * np.asarray(signs, dtype=unit.dtype)


def angular_error(pred_unit: np.ndarray, gt_unit: np.ndarray,
                  valid: np.ndarray) -> np.ndarray:
    """Per-pixel angle (degrees) between matched unit normals, valid pixels only."""
    cos = np.clip(np.sum(pred_unit * gt_unit, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))[valid]


def calibrate(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
    """Pick the best (perm, signs) over calibration (pred, gt, valid) triples.

    Returns ``(perm, signs, mean_error_deg)``.
    """
    scores: dict[tuple, list[float]] = {}
    for pred_unit, gt_unit, valid in pairs:
        for perm in _PERMS:
            reordered = pred_unit[:, :, list(perm)]
            for signs in _SIGNS:
                flipped = reordered * np.asarray(signs, dtype=reordered.dtype)
                ang = angular_error(flipped, gt_unit, valid)
                if ang.size:
                    scores.setdefault((perm, signs), []).append(float(ang.mean()))
    if not scores:
        return (0, 1, 2), (1, 1, 1), float("nan")
    best = min(scores, key=lambda k: np.mean(scores[k]))
    return best[0], best[1], float(np.mean(scores[best]))


def metrics(pred_unit, gt_unit, valid, perm, signs) -> dict[str, float]:
    """Angular-error stats for one image under a fixed convention."""
    ang = angular_error(apply_convention(pred_unit, perm, signs), gt_unit, valid)
    if ang.size < 10:
        return {}
    return {
        "mean": float(ang.mean()),
        "median": float(np.median(ang)),
        "rmse": float(np.sqrt(np.mean(ang ** 2))),
        "acc_11.25": float((ang < 11.25).mean()),
        "acc_22.5": float((ang < 22.5).mean()),
        "acc_30": float((ang < 30.0).mean()),
    }


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
