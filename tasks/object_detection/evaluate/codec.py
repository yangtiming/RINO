"""Oracle one-shot prompt + HSV-peak instance decode (masks + bboxes).

The prompt names which VOC classes appear and asks the editor to paint each
instance a distinct solid colour against pure black. The decoder clusters the
generated image in HSV space — background V-thresholded, achromatic 'white'
cluster S-thresholded, colourful pixels snapped to nearest hue-histogram peak
under circular distance — and splits each cluster by connected components.

Each surviving component yields one prediction ``(mask, bbox, score)`` where
``score = log1p(area)`` and ``bbox = (x0, y0, x1, y1)`` is the tight
axis-aligned box of the mask. Class labels are then assigned by best mask-IoU
against the GT instances (oracle class tagging), the same protocol used by
``instance_segmentation``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label as cc_label




def _find_hue_peaks(hue_hist: np.ndarray, n_color: int,
                    min_peak_frac: float = 0.005, merge_gap: int = 6) -> list[int]:
    sm = np.convolve(hue_hist, np.ones(5), mode="same")
    thr = n_color * min_peak_frac
    peaks = []
    for i in range(256):
        if sm[i] < thr:
            continue
        lo = sm[max(0, i - 4):i]
        hi = sm[i + 1:i + 5]
        lo_max = lo.max() if lo.size else 0
        hi_max = hi.max() if hi.size else 0
        if sm[i] >= lo_max and sm[i] >= hi_max:
            peaks.append(i)
    merged: list[int] = []
    for p in peaks:
        if merged and p - merged[-1] < merge_gap:
            if hue_hist[p] > hue_hist[merged[-1]]:
                merged[-1] = p
        else:
            merged.append(p)
    return merged


def _bbox_of(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def decode(
    image: Image.Image, hw: tuple[int, int], *,
    v_bg: int = 40, s_min: int = 60, min_peak_frac: float = 0.005,
    min_area: int = 200,
) -> list[tuple[np.ndarray, tuple[int, int, int, int], float]]:
    """HSV hue-peak decode -> list of (mask, bbox, score) at output (H, W)."""
    h_out, w_out = hw
    hsv = np.asarray(image.convert("HSV").resize((w_out, h_out), Image.NEAREST),
                     dtype=np.int32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    bg_mask = v <= v_bg
    white_mask = (~bg_mask) & (s < s_min)
    color_mask = (~bg_mask) & (~white_mask)

    out: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []

    if color_mask.any():
        hue_hist = np.bincount(h[color_mask], minlength=256).astype(float)
        n_color = int(color_mask.sum())
        peaks = _find_hue_peaks(hue_hist, n_color, min_peak_frac=min_peak_frac)
        if peaks:
            peaks_arr = np.array(peaks, dtype=np.int32)
            hc = h[color_mask]
            d = np.abs(((hc[:, None] - peaks_arr[None, :] + 128) % 256) - 128)
            nearest = d.argmin(axis=1).astype(np.int32)
            assign = -np.ones((h_out, w_out), dtype=np.int32)
            assign[color_mask] = nearest
            for k in range(len(peaks)):
                cluster = assign == k
                lbl, n = cc_label(cluster)
                for j in range(1, n + 1):
                    mask = lbl == j
                    area = int(mask.sum())
                    if area < min_area:
                        continue
                    bb = _bbox_of(mask)
                    if bb is None:
                        continue
                    out.append((mask, bb, float(np.log1p(area))))

    if white_mask.any():
        lbl, n = cc_label(white_mask)
        for j in range(1, n + 1):
            mask = lbl == j
            area = int(mask.sum())
            if area < min_area:
                continue
            bb = _bbox_of(mask)
            if bb is None:
                continue
            out.append((mask, bb, float(np.log1p(area))))

    return out


def decode_binary(
    image: Image.Image, hw: tuple[int, int], *,
    v_thr: int = 128, min_area: int = 200,
) -> list[tuple[np.ndarray, tuple[int, int, int, int], float]]:
    """Binary silhouette decode -> list of (mask, bbox, score).

    Foreground = pixel where ``max(R, G, B) > v_thr`` (i.e. anything brighter
    than the threshold; pure white passes, pure black fails). Connected
    components split spatially-disjoint white blobs into separate instances;
    components below ``min_area`` pixels are dropped. Score = ``log1p(area)``.

    Used by the per-class protocol, where the editor is asked to paint a pure
    white silhouette over each target on a pure black background — no need to
    distinguish instances by colour because per-class queries already fix the
    class label, and adjacent instances are split only spatially.
    """
    h_out, w_out = hw
    arr = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    fg = arr.max(axis=-1) > v_thr
    out: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []
    if not fg.any():
        return out
    lbl, n = cc_label(fg)
    for j in range(1, n + 1):
        mask = lbl == j
        area = int(mask.sum())
        if area < min_area:
            continue
        bb = _bbox_of(mask)
        if bb is None:
            continue
        out.append((mask, bb, float(np.log1p(area))))
    return out


def _rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """sRGB uint8 (H,W,3) -> CIE Lab float32 (H,W,3). Pure numpy."""
    arr = rgb_u8.astype(np.float32) / 255.0
    mask = arr > 0.04045
    lin = np.where(mask, ((arr + 0.055) / 1.055) ** 2.4, arr / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]], dtype=np.float32)
    xyz = lin @ M.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    e, k = 0.008856, 903.3
    fx = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * fx[..., 1] - 16
    a = 500 * (fx[..., 0] - fx[..., 1])
    b = 200 * (fx[..., 1] - fx[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def _kmeans(X: np.ndarray, k: int, iters: int = 20, seed: int = 0
            ) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(X)
    centers = [X[rng.integers(n)]]
    sub_idx = rng.choice(n, size=min(n, 50_000), replace=False)
    Xs = X[sub_idx]
    for _ in range(1, k):
        d = np.min(((Xs[:, None, :] - np.array(centers)[None]) ** 2).sum(2), axis=1)
        if d.sum() <= 0:
            centers.append(X[rng.integers(n)])
            continue
        probs = d / d.sum()
        centers.append(Xs[rng.choice(len(Xs), p=probs)])
    C = np.array(centers, dtype=np.float32)
    labels = np.zeros(n, dtype=np.int32)
    step = 200_000
    for _ in range(iters):
        for s in range(0, n, step):
            chunk = X[s:s + step]
            d = ((chunk[:, None, :] - C[None]) ** 2).sum(2)
            labels[s:s + step] = d.argmin(1)
        newC = np.array(
            [X[labels == j].mean(0) if (labels == j).any() else C[j]
             for j in range(k)], dtype=np.float32)
        if np.allclose(newC, C):
            C = newC
            break
        C = newC
    return labels, C


def decode_lab(
    image: Image.Image, hw: tuple[int, int], *,
    k: int = 20, spatial: float = 6.0, min_area: int = 200,
    bg_threshold: float = 30.0, seed: int = 0,
    downsample: int = 2, erosion_iters: int = 1,
) -> list[tuple[np.ndarray, tuple[int, int, int, int], float]]:
    """Lab+(x,y) k-means decode with optional morphological erosion.

    Features = [L, a, b, x*spatial, y*spatial] over foreground pixels (lum
    >= bg_threshold). Each cluster is split by connected components and
    filtered by ``min_area``. Each resulting mask is then eroded by
    ``erosion_iters`` 3x3 steps to peel halo before bbox + scoring.

    Returns list of (mask, bbox, score) with score=log1p(eroded area).
    """
    h_out, w_out = hw
    rgb_full = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    if downsample > 1:
        h_d, w_d = h_out // downsample, w_out // downsample
        rgb = np.asarray(Image.fromarray(rgb_full).resize((w_d, h_d), Image.NEAREST))
    else:
        h_d, w_d = h_out, w_out
        rgb = rgb_full

    lab = _rgb_to_lab(rgb)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    fg = lum >= bg_threshold
    if not fg.any():
        return []

    ys, xs = np.mgrid[0:h_d, 0:w_d]
    xs_n = xs.astype(np.float32) / w_d * 100.0 * spatial
    ys_n = ys.astype(np.float32) / h_d * 100.0 * spatial
    fg_flat = fg.reshape(-1)
    feat = np.concatenate([
        lab.reshape(-1, 3),
        xs_n.reshape(-1, 1),
        ys_n.reshape(-1, 1),
    ], axis=1)[fg_flat]

    if len(feat) < k:
        return []

    labels_fg, _ = _kmeans(feat, k, iters=15, seed=seed)
    labels_d = -np.ones(h_d * w_d, dtype=np.int32)
    labels_d[fg_flat] = labels_fg
    labels_d = labels_d.reshape(h_d, w_d)

    if downsample > 1:
        labels = np.asarray(
            Image.fromarray(labels_d.astype(np.int32) + 1, mode="I")
            .resize((w_out, h_out), Image.NEAREST)
        ).astype(np.int32) - 1
    else:
        labels = labels_d

    out: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []
    for j in range(k):
        cluster = labels == j
        if not cluster.any():
            continue
        lbl, n = cc_label(cluster)
        for c in range(1, n + 1):
            mask = lbl == c
            if erosion_iters > 0:
                mask = binary_erosion(mask, iterations=erosion_iters)
            area = int(mask.sum())
            if area < min_area:
                continue
            bb = _bbox_of(mask)
            if bb is None:
                continue
            out.append((mask, bb, float(np.log1p(area))))
    return out


_OFFSETS16 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1),
              (-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]
_OFFSETS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def _shift_bool(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys_src = slice(max(0,-dy), h-max(0,dy))
    xs_src = slice(max(0,-dx), w-max(0,dx))
    ys_dst = slice(max(0,dy), h-max(0,-dy))
    xs_dst = slice(max(0,dx), w-max(0,-dx))
    out[ys_dst, xs_dst] = mask[ys_src, xs_src]
    return out


def _grow_components(rgb: np.ndarray, bg: tuple, tau: float, offsets) -> np.ndarray:
    h, w = rgb.shape[:2]
    tau2 = tau * tau
    rgbi = rgb.astype(np.int32).reshape(-1, 3)
    bg_arr = np.array(bg, dtype=np.int32)
    d_bg = ((rgbi - bg_arr) ** 2).sum(1)
    is_bg = d_bg < tau2
    labels = np.where(is_bg, 0, -1).astype(np.int32)
    fg_idx = np.flatnonzero(~is_bg)
    cur = 0
    for start in fg_idx:
        if labels[start] != -1:
            continue
        cur += 1
        sr, sg, sb = rgbi[start]
        stack = [int(start)]
        labels[start] = cur
        while stack:
            q = stack.pop()
            qy, qx = divmod(q, w)
            for dy, dx in offsets:
                ny, nx = qy + dy, qx + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                n = ny * w + nx
                if labels[n] != -1:
                    continue
                dr = rgbi[n, 0] - sr; dg = rgbi[n, 1] - sg; db = rgbi[n, 2] - sb
                if dr * dr + dg * dg + db * db <= tau2:
                    labels[n] = cur
                    stack.append(n)
    return labels.reshape(h, w)


def _prune_small(labels: np.ndarray, theta_size: float) -> np.ndarray:
    h, w = labels.shape
    thresh = theta_size * h * w
    counts = np.bincount(labels.ravel())
    for lab in range(1, len(counts)):
        if counts[lab] and counts[lab] < thresh:
            labels[labels == lab] = 0
    return labels


def _prune_thin(labels: np.ndarray, theta_erosion: float) -> np.ndarray:
    for lab in np.unique(labels):
        if lab == 0:
            continue
        m = labels == lab
        eroded = m.copy()
        for dy, dx in _OFFSETS8:
            eroded &= _shift_bool(m, dy, dx)
        s = m.sum()
        if s == 0 or eroded.sum() / s < theta_erosion:
            labels[m] = 0
    return labels


def _bbox_area(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    return (y1 - y0 + 1) * (x1 - x0 + 1), (y0, y1, x0, x1)


def _merge_spatial(labels: np.ndarray, rgb: np.ndarray, tau: float, gamma: float
                    ) -> np.ndarray:
    labs = [int(l) for l in np.unique(labels) if l != 0]
    info = {}
    for l in labs:
        m = labels == l
        mean = rgb[m].mean(0)
        a, box = _bbox_area(m)
        info[l] = (mean, a, box)
    parent = {l: l for l in labs}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    tau2 = tau * tau
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            a, b = labs[i], labs[j]
            ma, aa, boxa = info[a]
            mb, ab, boxb = info[b]
            if ((ma - mb) ** 2).sum() > tau2:
                continue
            y0 = min(boxa[0], boxb[0]); y1 = max(boxa[1], boxb[1])
            x0 = min(boxa[2], boxb[2]); x1 = max(boxa[3], boxb[3])
            union_bbox = (y1 - y0 + 1) * (x1 - x0 + 1)
            if union_bbox <= gamma * (aa + ab):
                parent[find(a)] = find(b)
    out = labels.copy()
    for l in labs:
        r = find(l)
        if r != l:
            out[labels == l] = r
    return out


def decode_parse(
    image: Image.Image, hw: tuple[int, int], *,
    tau: float = 14.0, theta_size: float = 2e-4, theta_erosion: float = 0.1,
    gamma: float = 5.0, conn: int = 16,
    bg: tuple[int, int, int] = (0, 0, 0), min_area: int = 200,
) -> list[tuple[np.ndarray, tuple[int, int, int, int], float]]:
    """Vision Banana Appendix A 5-step multi-stage clustering decode.

    1) background distance < tau -> bg
    2) seed floodfill (16-neighbour), per-pixel colour-to-seed <= tau
    3) drop components with area < theta_size * H*W
    4) drop thin/halo components: 3x3 erosion retention ratio < theta_erosion
    5) merge same-colour components whose union bbox <= gamma * (a + b)

    Returns list of (mask, bbox, score) with score=log1p(area).
    """
    h_out, w_out = hw
    rgb = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    offsets = _OFFSETS16 if conn == 16 else _OFFSETS8
    labels = _grow_components(rgb, bg, tau, offsets)
    labels = _prune_small(labels, theta_size)
    labels = _prune_thin(labels, theta_erosion)
    labels = _merge_spatial(labels, rgb, tau, gamma)
    out: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []
    for l in np.unique(labels):
        if l == 0:
            continue
        m = labels == l
        area = int(m.sum())
        if area < min_area:
            continue
        bb = _bbox_of(m)
        if bb is None:
            continue
        out.append((m, bb, float(np.log1p(area))))
    return out


def decode_binary_open(
    image: Image.Image, hw: tuple[int, int], *,
    v_thr: int = 128, erosion_iters: int = 2, dilation_iters: int = 2,
    min_area: int = 200,
) -> list[tuple[np.ndarray, tuple[int, int, int, int], float]]:
    """Binary threshold -> opening -> CC -> bbox.

    The editor is asked for a near-binary white-on-black silhouette but in
    practice produces white with anti-aliased edges, faint halos, and bridges
    between adjacent instances. We:

      1. Threshold ``max(R,G,B) > v_thr`` to obtain a true binary mask.
      2. **Erode first** (``erosion_iters`` 3x3 steps) to break thin bridges
         between touching instances. Erosion must precede connected
         components — once two instances share even one foreground pixel,
         CC fuses them irreversibly.
      3. Connected components on the eroded foreground -> per-instance masks.
      4. **Dilate each component back** (``dilation_iters`` steps,
         conventionally == erosion_iters) so the mask recovers the area
         lost in step 2 without re-fusing instances split in step 3.
      5. Filter by ``min_area`` and emit ``(mask, bbox, log1p(area))``.

    Returns list of (mask, bbox, score).
    """
    h_out, w_out = hw
    arr = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    fg = arr.max(axis=-1) > v_thr
    if not fg.any():
        return []
    if erosion_iters > 0:
        fg = binary_erosion(fg, iterations=erosion_iters)
        if not fg.any():
            return []
    lbl, n = cc_label(fg)
    out: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []
    for j in range(1, n + 1):
        mask = lbl == j
        if dilation_iters > 0:
            mask = binary_dilation(mask, iterations=dilation_iters)
        area = int(mask.sum())
        if area < min_area:
            continue
        bb = _bbox_of(mask)
        if bb is None:
            continue
        out.append((mask, bb, float(np.log1p(area))))
    return out


def _iou_mask(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(inter / union)


def assign_classes_from_gt(
    preds: list[tuple[np.ndarray, tuple[int, int, int, int], float]],
    gt_instances: list[tuple[int, np.ndarray, tuple[int, int, int, int]]],
    *, default_class: int = 0,
) -> list[tuple[int, np.ndarray, tuple[int, int, int, int], float]]:
    """Tag each predicted (mask, bbox, score) with the class of its best
    mask-IoU GT instance."""
    out = []
    for mask, bb, score in preds:
        best_iou, best_c = 0.0, default_class
        for c, gm, _gbb in gt_instances:
            v = _iou_mask(mask, gm)
            if v > best_iou:
                best_iou, best_c = v, c
        out.append((best_c, mask, bb, score))
    return out
