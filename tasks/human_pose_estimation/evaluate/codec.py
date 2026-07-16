"""Encode/decode 2D human pose <-> RGB skeleton, color-free.

Pipeline: the image-edit model repaints a person crop as an OpenPose-style
colored stick figure; we recover COCO-17 keypoints from that image. Editors do
not reproduce a fixed color palette reliably, so decoding is **color-agnostic**:

  1. letterbox the crop into a fixed 512x768 canvas (constant shape for the model);
  2. detect joint candidates as peaks of the foreground distance transform
     (joint discs are thicker than the bones, so the DT peak sits on the disc);
  3. label the 12 body joints by ICP-refined Hungarian matching to a canonical
     upright pose template (scale+translation only — never rotation, so the
     template can't flip and put the head at the bottom);
  4. place the 5 head joints (nose/eyes/ears) from a fine local detection in a
     small head box, pulled toward the nose (the drawn face loop is oversized).

`decode_pose` returns (17,3) `(x, y, confidence)` in canvas pixels;
`unletterbox_kpts` maps them back to crop pixels.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

CANVAS = (512, 768)          # (W, H) fixed model canvas

# --- COCO 17-keypoint definition ------------------------------------------
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
N_COCO = 17
BODY = list(range(5, 17))            # 12 body joints (head joints 0..4 handled apart)

COCO_SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
    (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
    (1, 3), (2, 4), (3, 5), (4, 6),
]

# OpenPose 18-joint palette, gathered into COCO order (visualisation only;
# decoding does NOT rely on these colors).
_OPENPOSE = np.array([
    [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0],
    [85, 255, 0], [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255],
    [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255],
    [255, 0, 255], [255, 0, 170], [255, 0, 85],
], dtype=np.float32)
_COCO_TO_OP = [0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10]
COCO_COLORS = _OPENPOSE[_COCO_TO_OP]

# Canonical normalised COCO pose (person facing camera; y down). Person-LEFT
# appears on image-right, matching COCO's person-centric labels.
TEMPLATE = np.array([
    [0.50, 0.06], [0.46, 0.05], [0.54, 0.05], [0.42, 0.06], [0.58, 0.06],
    [0.62, 0.22], [0.38, 0.22], [0.68, 0.38], [0.32, 0.38], [0.70, 0.53],
    [0.30, 0.53], [0.58, 0.56], [0.42, 0.56], [0.58, 0.76], [0.42, 0.76],
    [0.58, 0.96], [0.42, 0.96],
])


# --- letterbox ------------------------------------------------------------
def letterbox(crop: Image.Image, size: tuple[int, int] = CANVAS):
    """Fit `crop` into a fixed (W,H) black canvas, keeping aspect ratio.
    Returns (canvas, scale, off_x, off_y)."""
    W, H = size
    cw, ch = crop.size
    scale = min(W / cw, H / ch)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas.paste(crop.resize((nw, nh), Image.BILINEAR), (ox, oy))
    return canvas, float(scale), int(ox), int(oy)


def unletterbox_kpts(kpts: np.ndarray, scale: float, ox: int, oy: int) -> np.ndarray:
    """Map keypoints from canvas coords back to crop coords."""
    out = kpts.copy()
    f = out[:, 2] > 0
    out[f, 0] = (out[f, 0] - ox) / scale
    out[f, 1] = (out[f, 1] - oy) / scale
    return out


# --- detection (color-free) -----------------------------------------------
def detect_peaks(gen: Image.Image, sat_thresh: float = 60.0,
                 min_radius: float = 2.5, nms: int = 12) -> np.ndarray:
    """Foreground distance-transform peaks -> (k,3) array of (x, y, radius)."""
    rgb = np.asarray(gen.convert("RGB"), dtype=np.float32)
    mask = (rgb.max(-1) - rgb.min(-1)) > sat_thresh
    if mask.sum() < 10:
        return np.zeros((0, 3))
    dt = ndimage.distance_transform_edt(mask)
    mx = ndimage.maximum_filter(dt, size=nms)
    ys, xs = np.nonzero((dt == mx) & (dt >= min_radius))
    pts = np.stack([xs, ys, dt[ys, xs]], 1).astype(np.float32)
    pts = pts[np.argsort(-pts[:, 2])]
    keep = []                                   # greedy NMS by radius
    for p in pts:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > nms ** 2 for q in keep):
            keep.append(p)
    return np.array(keep) if keep else np.zeros((0, 3))


def _label_head(gen: Image.Image, out: np.ndarray, center, shoulder_w: float):
    """Fine local detection in a head box -> nose/eyes/ears (pulled toward nose
    since the drawn face loop is oversized). Falls back to a single head point."""
    cx, cy = center
    box = max(12, int(0.45 * shoulder_w))
    rgb = np.asarray(gen.convert("RGB"), dtype=np.float32)
    H, W = rgb.shape[:2]
    x0, x1 = max(0, int(cx - box)), min(W, int(cx + box))
    y0, y1 = max(0, int(cy - box)), min(H, int(cy + box))
    sub = rgb[y0:y1, x0:x1]
    head = [(cx, cy, 1.0)] * 5
    if sub.size:
        m = (sub.max(-1) - sub.min(-1)) > 60
        if m.sum() > 6:
            dt = ndimage.distance_transform_edt(m)
            mx = ndimage.maximum_filter(dt, size=5)
            ys, xs = np.nonzero((dt == mx) & (dt >= 1.5))
            pk = sorted(zip(xs + x0, ys + y0, dt[ys, xs]), key=lambda p: -p[2])
            kept = []
            for p in pk:
                if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 36 for q in kept):
                    kept.append(p)
            if len(kept) >= 3:
                nose = max(kept, key=lambda p: p[1])           # lowest = nose
                rest = sorted([p for p in kept if p is not nose], key=lambda p: p[0])

                def shrink(p, f):
                    return (nose[0] + f * (p[0] - nose[0]),
                            nose[1] + f * (p[1] - nose[1]), p[2])
                # COCO person-centric: image-left = person-right.
                if len(rest) >= 4:
                    r_ear, r_eye = shrink(rest[0], .75), shrink(rest[1], .45)
                    l_eye, l_ear = shrink(rest[-2], .45), shrink(rest[-1], .75)
                    head = [nose, l_eye, r_eye, l_ear, r_ear]
                else:
                    r_eye, l_eye = shrink(rest[0], .45), shrink(rest[-1], .45)
                    head = [nose, l_eye, r_eye, l_eye, r_eye]
    for j in range(5):
        out[j] = head[j]


def decode_pose(gen: Image.Image, iters: int = 4) -> np.ndarray:
    """Generated RGB skeleton -> (17,3) keypoints (x, y, confidence), color-free."""
    pts = detect_peaks(gen)
    out = np.zeros((N_COCO, 3), np.float32)
    if len(pts) < 4:
        return out
    xy = pts[:, :2]
    btmpl = TEMPLATE[BODY]
    mn, mx = xy.min(0), xy.max(0)
    span = np.maximum(mx - mn, 1.0)
    tmpl = btmpl * span + mn
    used = np.zeros(len(pts), bool)
    s, t = 1.0, np.zeros(2)
    for _ in range(iters):
        cost = np.linalg.norm(xy[:, None, :] - tmpl[None, :, :], axis=-1)
        ri, ci = linear_sum_assignment(cost)
        out[:] = 0
        used[:] = False
        for r, c in zip(ri, ci):
            out[BODY[c]] = (pts[r, 0], pts[r, 1], pts[r, 2])
            used[r] = True
        f = np.array([out[j, 2] > 0 for j in BODY])
        if f.sum() < 4:
            break
        # scale + translation ONLY (no rotation): people are upright, so a
        # rotating fit can flip the template 180deg (head ends at the bottom).
        src, dst = btmpl[f], out[np.array(BODY)[f], :2]
        muS, muD = src.mean(0), dst.mean(0)
        s = np.sqrt(((dst - muD) ** 2).sum() / (((src - muS) ** 2).sum() + 1e-9))
        t = muD - s * muS
        tmpl = s * btmpl + t
    nose_xy = s * TEMPLATE[0] + t
    free = np.where(~used)[0]
    if len(free):
        k = free[np.argmin(np.linalg.norm(xy[free] - nose_xy, axis=1))]
        _label_head(gen, out, (pts[k, 0], pts[k, 1]),
                    float(s * np.linalg.norm(TEMPLATE[5] - TEMPLATE[6])))
    return out


# --- visualisation --------------------------------------------------------
def encode_pose(kpts: np.ndarray, hw: tuple[int, int],
                radius: int = 3, line: int = 2) -> np.ndarray:
    """(17,3) keypoints -> uint8 RGB skeleton on black (for sanity strips)."""
    h, w = hw
    img = Image.new("RGB", (w, h), (0, 0, 0))
    d = ImageDraw.Draw(img)
    vis = kpts[:, 2] > 0
    for a, b in COCO_SKELETON:
        if vis[a] and vis[b]:
            d.line([tuple(kpts[a, :2]), tuple(kpts[b, :2])],
                   fill=tuple(int(c) for c in COCO_COLORS[a]), width=line)
    for j in range(N_COCO):
        if vis[j]:
            x, y = kpts[j, :2]
            d.ellipse([x - radius, y - radius, x + radius, y + radius],
                      fill=tuple(int(c) for c in COCO_COLORS[j]))
    return np.asarray(img)
