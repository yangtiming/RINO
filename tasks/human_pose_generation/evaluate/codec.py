"""OpenPose-style skeleton renderer (input encoder for the editor).

Vendored from `third_party/StablePose/eval_pose.py:draw_humansd_skeleton`,
which is itself the HumanSD reference renderer. This is the *exact*
conditioning image format consumed by ControlNet-OpenPose, HumanSD, and
Stable-Pose — by using the same renderer we guarantee that our editor inputs
match the baseline inputs the papers report.

Schema:
    - 17 COCO keypoints per person (nose, eyes, ears, shoulders, elbows,
      wrists, hips, knees, ankles), in (x, y, conf) order.
    - 16 limb segments connecting them.
    - Each limb drawn as a coloured line + filled circles at both endpoints.
    - Image background is solid black (np.zeros).
"""

from __future__ import annotations

import cv2
import numpy as np
import seaborn as sns

HUMANSD_SKELETON = [
    (0,  0,  1), (1,  0,  2),
    (2,  1,  3), (3,  2,  4),
    (4,  3,  5), (5,  4,  6),
    (6,  5,  7), (7,  6,  8),
    (8,  7,  9), (9,  8, 10),
    (10, 5, 11), (11, 6, 12),
    (12,11, 13), (13,12, 14),
    (14,13, 15), (15,14, 16),
]
LINE_WIDTH = 10
COLORS = sns.color_palette("hls", len(HUMANSD_SKELETON))     # 16 hues


def render_skeleton(keypoints: np.ndarray,
                    height: int,
                    width: int,
                    keypoint_thresh: float = 0.05) -> np.ndarray:
    """Render the OpenPose-style skeleton.

    Args:
        keypoints: (N_persons, 17, 3) in (x, y, conf) order.
        height, width: output canvas size.
        keypoint_thresh: drop keypoints with conf <= this value.

    Returns:
        BGR uint8 image of shape (H, W, 3). Black background, coloured stick figure.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for person in keypoints:
        if person.sum() == 0:
            continue
        for limb_idx, ka, kb in HUMANSD_SKELETON:
            if person[ka, 2] <= keypoint_thresh or person[kb, 2] <= keypoint_thresh:
                continue
            colour = tuple(int(255 * c) for c in COLORS[limb_idx])
            pa = (int(person[ka, 0]), int(person[ka, 1]))
            pb = (int(person[kb, 0]), int(person[kb, 1]))
            cv2.line(img, pa, pb, colour, LINE_WIDTH)
            cv2.circle(img, pa, LINE_WIDTH // 2, colour, -1)
            cv2.circle(img, pb, LINE_WIDTH // 2, colour, -1)
    return img


def render_skeleton_rgb(keypoints: np.ndarray, height: int, width: int,
                        keypoint_thresh: float = 0.05) -> np.ndarray:
    """Same as render_skeleton but returns RGB for PIL.Image.fromarray."""
    return render_skeleton(keypoints, height, width, keypoint_thresh)[..., ::-1].copy()
