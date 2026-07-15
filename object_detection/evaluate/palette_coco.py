"""COCO 2017 detection classes (80 things).

The official COCO category IDs are non-contiguous in the range 1..90 (some
ids skipped for stuff classes that never made it into the thing taxonomy);
we map them to a contiguous 0..79 index for internal use, which is what the
per-class arrays in metrics.py / palette_coco expect.
"""

from __future__ import annotations

#: 80 COCO thing classes, ordered by their canonical category_id.
#: ``COCO_CLASSES[i]`` is the human-readable name of contiguous index i.
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

#: COCO category_id (1..90 with gaps) -> contiguous index (0..79).
COCO_CAT_IDS = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]
CAT_ID_TO_IDX = {cid: i for i, cid in enumerate(COCO_CAT_IDS)}
IDX_TO_CAT_ID = {i: cid for i, cid in enumerate(COCO_CAT_IDS)}

N_CLASSES = len(COCO_CLASSES)
assert N_CLASSES == 80
assert len(COCO_CAT_IDS) == 80


def _evenly_spaced_colours(n: int) -> list[tuple[int, int, int]]:
    """Generate ``n`` visually distinct RGB colours via HSV golden-angle walk."""
    import colorsys
    out = []
    for i in range(n):
        h = (i * 0.6180339887498949) % 1.0
        # Vary S/V a bit by position so adjacent ones are easier to distinguish.
        s = 0.55 + 0.4 * ((i // 8) % 2)
        v = 0.85 - 0.15 * ((i // 4) % 2)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return out


#: Per-class RGB for visualisation overlays (not used for decoding).
COCO_VIS_COLOURS = _evenly_spaced_colours(N_CLASSES)
