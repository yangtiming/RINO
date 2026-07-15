"""Oracle one-shot instance segmentation prompt + HSV-peak decode.

The prompt names which thing classes appear in the image and asks the editor
to paint each instance a distinct solid colour. We decode by clustering the
generated image in HSV space: background is V-thresholded (model is told to
paint everything else pure black), achromatic pixels are S-thresholded into a
single 'white' cluster, and each colourful pixel is snapped to the nearest
peak in the hue histogram (circular distance). This decouples colour identity
(hue) from within-instance shading (S/V), so internal gradients don't fragment
a single object the way naive RGB quantisation does. Connected components
then split spatially-disjoint same-hue blobs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label as cc_label


def decode_diff(
    original: Image.Image, edited: Image.Image, hw: tuple[int, int], *,
    thr_l1: int = 40, erosion_iters: int = 1, dilation_iters: int = 1,
    min_area: int = 200,
) -> list[tuple[np.ndarray, float]]:
    """Edit-then-diff decoder for SACo / multi-instance NP queries.

    The editor is prompted to paint every instance of the noun-phrase a
    solid colour while leaving every other pixel untouched (see
    ``prompt_diff.txt``). We threshold per-pixel L∞ RGB diff between the
    source image and the editor's output to recover all changed regions,
    split into connected components, and keep every component above
    ``min_area`` as one predicted instance.

    For positive NP queries this gives finer mask boundaries than the
    binary-mask prompt (the editor preserves the original geometry).
    For negative NP queries (NP absent), an ideal editor leaves the image
    unchanged → diff ≈ 0 → 0 predicted instances, which is exactly the
    behaviour needed to lift IL_MCC above zero.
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
        return []

    work = fg
    if erosion_iters > 0:
        eroded = binary_erosion(work, iterations=erosion_iters)
        if eroded.any():
            work = eroded

    lbl, n = cc_label(work)
    out: list[tuple[np.ndarray, float]] = []
    for k in range(1, n + 1):
        comp = lbl == k
        area = int(comp.sum())
        if area < min_area:
            continue
        if dilation_iters > 0:
            comp = binary_dilation(comp, iterations=dilation_iters)
        out.append((comp, float(np.log1p(area))))
    return out


def _find_hue_peaks(hue_hist: np.ndarray, n_color: int,
                    min_peak_frac: float = 0.005, merge_gap: int = 6) -> list[int]:
    """Local-max peaks on smoothed hue histogram, then merge near-duplicates."""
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


def decode(
    image: Image.Image, hw: tuple[int, int], *,
    v_bg: int = 40, s_min: int = 60, min_peak_frac: float = 0.005,
    min_area: int = 200,
    # legacy kw kept so callers passing `quant_bins=` don't blow up.
    quant_bins: int | None = None, bg_threshold: float | None = None,
) -> list[tuple[np.ndarray, float]]:
    """HSV hue-peak instance decode.

    1. V<=v_bg pixels -> background (dropped).
    2. S<s_min pixels -> single 'white/gray' cluster.
    3. Remaining colourful pixels: histogram their hue, find peaks (smoothed
       local maxima with circular min-gap merging), snap each pixel to its
       nearest peak using circular hue distance.
    4. Each cluster (peaks + the white class) is split into connected
       components and filtered by ``min_area``.

    Returns ``[(mask, score)]`` sorted implicitly by caller. Score is
    ``log1p(area)`` so larger confident blobs sort first under AP.
    """
    del quant_bins, bg_threshold  # accepted for backwards-compat; unused
    h_out, w_out = hw
    rgb = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    hsv = np.asarray(image.convert("HSV").resize((w_out, h_out), Image.NEAREST),
                     dtype=np.int32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    bg_mask = v <= v_bg
    white_mask = (~bg_mask) & (s < s_min)
    color_mask = (~bg_mask) & (~white_mask)

    out: list[tuple[np.ndarray, float]] = []

    if color_mask.any():
        hue_hist = np.bincount(h[color_mask], minlength=256).astype(float)
        n_color = int(color_mask.sum())
        peaks = _find_hue_peaks(hue_hist, n_color, min_peak_frac=min_peak_frac)
        if peaks:
            peaks_arr = np.array(peaks, dtype=np.int32)
            hc = h[color_mask]
            # circular distance to each peak, argmin over peaks
            d = np.abs(((hc[:, None] - peaks_arr[None, :] + 128) % 256) - 128)
            nearest = d.argmin(axis=1).astype(np.int32)
            # full-image assignment array; -1 for non-colour pixels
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
                    out.append((mask, float(np.log1p(area))))

    # White / achromatic cluster — also split by CC, filter by area.
    if white_mask.any():
        lbl, n = cc_label(white_mask)
        for j in range(1, n + 1):
            mask = lbl == j
            area = int(mask.sum())
            if area < min_area:
                continue
            out.append((mask, float(np.log1p(area))))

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
    """k-means++ init, Lloyd updates, chunked assignment for memory."""
    rng = np.random.default_rng(seed)
    n = len(X)
    centers = [X[rng.integers(n)]]
    # k-means++ init on a subsample (n can be 2M, full-pass O(n*k) is fine but slow)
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


def decode_binary(
    image: Image.Image, hw: tuple[int, int], *,
    v_thr: int = 128, invert: bool = False, min_area: int = 200,
) -> list[tuple[np.ndarray, float]]:
    """Decode a binary mask into instance masks by connected components.

    Default: white = foreground, black = background (fg = max(RGB) > v_thr).
    With invert=True: black = foreground, white = background
    (fg = max(RGB) < v_thr). Disconnected fg blobs become separate
    instances. Score = log1p(area)."""
    h, w = hw
    arr = np.asarray(image.resize((w, h), Image.NEAREST))
    fg = (arr.max(axis=-1) < v_thr) if invert else (arr.max(axis=-1) > v_thr)
    if not fg.any():
        return []
    cc, n = cc_label(fg)
    out = []
    for k in range(1, n + 1):
        m = cc == k
        a = int(m.sum())
        if a < min_area:
            continue
        out.append((m, float(np.log1p(a))))
    return out


def decode_red(
    image: Image.Image, hw: tuple[int, int], *,
    r_thr: int = 128, margin: int = 50, min_area: int = 200,
) -> list[tuple[np.ndarray, float]]:
    """Decode a "red on black" mask: pixel is foreground if the red channel
    is high AND clearly dominates green and blue. Disconnected red blobs
    become separate instances."""
    h, w = hw
    arr = np.asarray(image.resize((w, h), Image.NEAREST))
    R, G, B = arr[..., 0].astype(np.int32), arr[..., 1].astype(np.int32), arr[..., 2].astype(np.int32)
    fg = (R > r_thr) & (R - G > margin) & (R - B > margin)
    if not fg.any():
        return []
    cc, n = cc_label(fg)
    out = []
    for k in range(1, n + 1):
        m = cc == k
        a = int(m.sum())
        if a < min_area:
            continue
        out.append((m, float(np.log1p(a))))
    return out


def decode_lab(
    image: Image.Image, hw: tuple[int, int], *,
    k: int = 20, spatial: float = 6.0, min_area: int = 200,
    bg_threshold: float = 30.0, seed: int = 0,
    downsample: int = 2,
) -> list[tuple[np.ndarray, float]]:
    """Lab+(x,y) k-means decoder.

    Features = [L, a, b, x*spatial, y*spatial] where xy are normalised 0..100.
    Spatial term biases clusters toward connected blobs without forcing
    strict spatial-only segmentation. Each cluster is then split by CC and
    filtered by ``min_area``. Background (luminance < bg_threshold) is
    excluded before clustering.

    ``downsample``: integer factor for the k-means stage (we still output at
    full ``hw`` via nearest-neighbour upsampling of the label map). Default 2
    gives ~4x speedup with minimal quality loss.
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

    out: list[tuple[np.ndarray, float]] = []
    for j in range(k):
        cluster = labels == j
        if not cluster.any():
            continue
        lbl, n = cc_label(cluster)
        for c in range(1, n + 1):
            mask = lbl == c
            area = int(mask.sum())
            if area < min_area:
                continue
            out.append((mask, float(np.log1p(area))))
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
    """Seed floodfill: distance to seed colour <= tau."""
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
) -> list[tuple[np.ndarray, float]]:
    """Vision Banana Appendix A 5-step multi-stage clustering decoder.

    1) background distance < tau -> bg
    2) seed floodfill (conn-neighbourhood), per-pixel colour-to-seed <= tau
    3) drop components with area < theta_size * H*W
    4) drop thin halo components: 3x3 erosion retention ratio < theta_erosion
    5) merge same-colour components whose union bbox <= gamma * (a + b)
    """
    h_out, w_out = hw
    rgb = np.asarray(image.convert("RGB").resize((w_out, h_out), Image.NEAREST))
    offsets = _OFFSETS16 if conn == 16 else _OFFSETS8
    labels = _grow_components(rgb, bg, tau, offsets)
    labels = _prune_small(labels, theta_size)
    labels = _prune_thin(labels, theta_erosion)
    labels = _merge_spatial(labels, rgb, tau, gamma)
    out: list[tuple[np.ndarray, float]] = []
    for l in np.unique(labels):
        if l == 0:
            continue
        m = labels == l
        area = int(m.sum())
        if area < min_area:
            continue
        out.append((m, float(np.log1p(area))))
    return out


def assign_classes_from_gt(
    masks: list[tuple[np.ndarray, float]],
    gt_instances: list[tuple[int, np.ndarray]],
    *, default_class: int = 0,
) -> list[tuple[int, np.ndarray, float]]:
    """Tag each predicted mask with the class of its best-IoU GT instance."""
    out = []
    for mask, score in masks:
        best_iou, best_c = 0.0, default_class
        m_sum = int(mask.sum())
        for c, gm in gt_instances:
            inter = int(np.logical_and(mask, gm).sum())
            if inter == 0:
                continue
            union = m_sum + int(gm.sum()) - inter
            iou = inter / max(union, 1)
            if iou > best_iou:
                best_iou, best_c = iou, c
        out.append((best_c, mask, score))
    return out
