"""Per-dataset panoptic palettes: class names, thing/stuff split, prompt
colours and visualization colours. One :class:`Palette` per dataset, selected
by :func:`load` (``"cityscapes"`` / ``"ade20k"`` / ``"coco"``).

A panoptic map is the canonical ``enc`` array (see ``metrics``): ``0`` for void
and ``(train_id + 1) * 1000 + instance_idx`` per segment. ``train_id`` indexes
``CLASSES``. ``THING_TRAIN_IDS`` are countable objects (split into per-instance
segments); the rest are stuff (one segment per class).

Prompt colours -- the flat colour the model is asked to paint each class, and the
colour decoded back by nearest match -- are assigned by :meth:`Palette.assign`:

* Cityscapes (19 classes) has a fixed, distinct colour per class.
* ADE20K (150) / COCO (133) have too many classes to name unique colours, so
  each *present* class is assigned a colour from a shared pool *per image* (the
  oracle protocol -- only the classes in an image need to be distinguished).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IGNORE = 255
INSTANCE_OFFSET = 1000
DATASETS = ("cityscapes", "ade20k", "coco")


@dataclass
class Palette:
    name: str
    classes: list
    thing_train_ids: frozenset
    stuff_train_ids: frozenset
    vis_colours: list
    prompt_colours: list | None = None      # fixed (name, rgb) per train_id
    colour_pool: list | None = None          # shared (name, rgb) pool, per-image
    label_to_train_map: dict | None = None   # Cityscapes labelId -> train_id
    cat_id_to_train: dict | None = None       # COCO category_id -> train_id

    def assign(self, present: list) -> list:
        """Map each present train_id to a distinct (train_id, name, rgb) colour.

        Fixed-colour datasets use their permanent per-class colour; pool datasets
        cycle the shared pool (colours repeat only if an image holds more present
        classes than the pool size)."""
        if self.prompt_colours is not None:
            return [(t, self.prompt_colours[t][0], self.prompt_colours[t][1])
                    for t in present]
        pool = self.colour_pool
        return [(t, pool[k % len(pool)][0], pool[k % len(pool)][1])
                for k, t in enumerate(present)]

    def label_to_train(self, label_ids: np.ndarray) -> np.ndarray:
        """Cityscapes labelIds -> train ids (IGNORE for non-eval labels)."""
        out = np.full(label_ids.shape, IGNORE, dtype=np.int32)
        for lid, t in self.label_to_train_map.items():
            out[label_ids == lid] = t
        return out


# ----- Cityscapes (19 classes, fixed per-class prompt colours) -----
_CS_CLASSES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
 'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
_CS_THING = frozenset([11, 12, 13, 14, 15, 16, 17, 18])
_CS_PROMPT_COLOURS = [('red', (255, 0, 0)), ('yellow', (255, 255, 0)), ('orange', (255, 165, 0)),
 ('purple', (128, 0, 128)), ('brown', (139, 69, 19)),
 ('magenta', (255, 0, 255)), ('dark yellow', (200, 200, 0)),
 ('pink', (255, 192, 203)), ('green', (0, 255, 0)),
 ('light green', (144, 238, 144)), ('cyan', (0, 255, 255)),
 ('blue', (0, 0, 255)), ('dark blue', (0, 0, 128)),
 ('white', (255, 255, 255)), ('gray', (128, 128, 128)),
 ('dark green', (0, 128, 0)), ('dark red', (128, 0, 0)),
 ('light blue', (128, 128, 255)), ('light pink', (255, 182, 193))]
_CS_VIS = [(128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156),
 (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0),
 (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60), (255, 0, 0),
 (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230),
 (119, 11, 32)]
_CS_LABEL_TO_TRAIN = {7: 0,
 8: 1,
 11: 2,
 12: 3,
 13: 4,
 17: 5,
 19: 6,
 20: 7,
 21: 8,
 22: 9,
 23: 10,
 24: 11,
 25: 12,
 26: 13,
 27: 14,
 28: 15,
 31: 16,
 32: 17,
 33: 18}

# ----- ADE20K-150 (semantic class + instance grouping; pool colours) -----
_ADE_CLASSES = ['wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road', 'bed',
 'windowpane', 'grass', 'cabinet', 'sidewalk', 'person', 'earth', 'door',
 'table', 'mountain', 'plant', 'curtain', 'chair', 'car', 'water', 'painting',
 'sofa', 'shelf', 'house', 'sea', 'mirror', 'rug', 'field', 'armchair',
 'seat', 'fence', 'desk', 'rock', 'wardrobe', 'lamp', 'bathtub', 'railing',
 'cushion', 'base', 'box', 'column', 'signboard', 'chest of drawers',
 'counter', 'sand', 'sink', 'skyscraper', 'fireplace', 'refrigerator',
 'grandstand', 'path', 'stairs', 'runway', 'case', 'pool table', 'pillow',
 'screen door', 'stairway', 'river', 'bridge', 'bookcase', 'blind',
 'coffee table', 'toilet', 'flower', 'book', 'hill', 'bench', 'countertop',
 'stove', 'palm', 'kitchen island', 'computer', 'swivel chair', 'boat', 'bar',
 'arcade machine', 'hovel', 'bus', 'towel', 'light', 'truck', 'tower',
 'chandelier', 'awning', 'streetlight', 'booth', 'television receiver',
 'airplane', 'dirt track', 'apparel', 'pole', 'land', 'bannister',
 'escalator', 'ottoman', 'bottle', 'buffet', 'poster', 'stage', 'van', 'ship',
 'fountain', 'conveyer belt', 'canopy', 'washer', 'plaything',
 'swimming pool', 'stool', 'barrel', 'basket', 'waterfall', 'tent', 'bag',
 'minibike', 'cradle', 'oven', 'ball', 'food', 'step', 'tank', 'trade name',
 'microwave', 'pot', 'animal', 'bicycle', 'lake', 'dishwasher', 'screen',
 'blanket', 'sculpture', 'hood', 'sconce', 'vase', 'traffic light', 'tray',
 'ashcan', 'fan', 'pier', 'crt screen', 'plate', 'monitor', 'bulletin board',
 'shower', 'radiator', 'glass', 'clock', 'flag']
_ADE_THING = frozenset([1, 7, 8, 10, 12, 14, 15, 18, 19, 20, 22, 23, 24, 27, 30, 31, 32, 33, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 47, 49, 50, 53, 55, 56, 57, 58, 62, 64, 65, 66, 67, 69, 70, 71, 72, 73, 74, 75, 76, 78, 80, 81, 82, 83, 85, 86, 87, 88, 89, 90, 92, 93, 95, 97, 98, 101, 102, 103, 104, 107, 108, 110, 111, 112, 115, 116, 118, 119, 120, 121, 123, 124, 125, 126, 127, 129, 130, 132, 133, 134, 135, 136, 137, 138, 139, 142, 143, 144, 146, 147, 148, 149])
_ADE_VIS = [(242, 72, 72), (72, 122, 242), (171, 242, 72), (242, 72, 221),
 (72, 242, 213), (242, 164, 72), (114, 72, 242), (79, 242, 72),
 (242, 72, 129), (72, 178, 242), (228, 242, 72), (206, 72, 242),
 (72, 242, 157), (242, 107, 72), (72, 87, 242), (136, 242, 72),
 (242, 72, 186), (72, 235, 242), (242, 199, 72), (149, 72, 242),
 (72, 242, 100), (242, 72, 94), (72, 143, 242), (193, 242, 72),
 (241, 72, 242), (72, 242, 192), (242, 142, 72), (93, 72, 242),
 (101, 242, 72), (242, 72, 151), (72, 200, 242), (242, 234, 72),
 (185, 72, 242), (72, 242, 135), (242, 86, 72), (72, 108, 242),
 (158, 242, 72), (242, 72, 207), (72, 242, 227), (242, 177, 72),
 (128, 72, 242), (72, 242, 78), (242, 72, 115), (72, 165, 242),
 (214, 242, 72), (220, 72, 242), (72, 242, 170), (242, 121, 72),
 (72, 73, 242), (123, 242, 72), (242, 72, 172), (72, 222, 242),
 (242, 212, 72), (163, 72, 242), (72, 242, 113), (242, 72, 80),
 (72, 130, 242), (179, 242, 72), (242, 72, 229), (72, 242, 205),
 (242, 156, 72), (106, 72, 242), (88, 242, 72), (242, 72, 137),
 (72, 187, 242), (236, 242, 72), (198, 72, 242), (72, 242, 148),
 (242, 99, 72), (72, 95, 242), (144, 242, 72), (242, 72, 194), (72, 242, 240),
 (242, 191, 72), (141, 72, 242), (72, 242, 92), (242, 72, 102),
 (72, 152, 242), (201, 242, 72), (233, 72, 242), (72, 242, 183),
 (242, 134, 72), (85, 72, 242), (109, 242, 72), (242, 72, 159),
 (72, 208, 242), (242, 226, 72), (176, 72, 242), (72, 242, 127),
 (242, 77, 72), (72, 117, 242), (166, 242, 72), (242, 72, 216),
 (72, 242, 219), (242, 169, 72), (120, 72, 242), (74, 242, 72),
 (242, 72, 124), (72, 173, 242), (223, 242, 72), (211, 72, 242),
 (72, 242, 162), (242, 112, 72), (72, 82, 242), (131, 242, 72),
 (242, 72, 180), (72, 230, 242), (242, 204, 72), (155, 72, 242),
 (72, 242, 105), (242, 72, 89), (72, 138, 242), (188, 242, 72),
 (242, 72, 237), (72, 242, 197), (242, 147, 72), (98, 72, 242), (96, 242, 72),
 (242, 72, 145), (72, 195, 242), (242, 239, 72), (190, 72, 242),
 (72, 242, 140), (242, 91, 72), (72, 103, 242), (153, 242, 72),
 (242, 72, 202), (72, 242, 232), (242, 182, 72), (133, 72, 242),
 (72, 242, 83), (242, 72, 110), (72, 160, 242), (209, 242, 72),
 (225, 72, 242), (72, 242, 175), (242, 126, 72), (76, 72, 242),
 (118, 242, 72), (242, 72, 167), (72, 217, 242), (242, 217, 72),
 (168, 72, 242), (72, 242, 118), (242, 72, 75), (72, 125, 242),
 (174, 242, 72), (242, 72, 224), (72, 242, 210), (242, 161, 72)]

# ----- COCO panoptic val2017 (133 classes; pool colours) -----
_COCO_CLASSES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush', 'banner',
 'blanket', 'bridge', 'cardboard', 'counter', 'curtain', 'door-stuff',
 'floor-wood', 'flower', 'fruit', 'gravel', 'house', 'light', 'mirror-stuff',
 'net', 'pillow', 'platform', 'playingfield', 'railroad', 'river', 'road',
 'roof', 'sand', 'sea', 'shelf', 'snow', 'stairs', 'tent', 'towel',
 'wall-brick', 'wall-stone', 'wall-tile', 'wall-wood', 'water-other',
 'window-blind', 'window-other', 'tree-merged', 'fence-merged',
 'ceiling-merged', 'sky-other-merged', 'cabinet-merged', 'table-merged',
 'floor-other-merged', 'pavement-merged', 'mountain-merged', 'grass-merged',
 'dirt-merged', 'paper-merged', 'food-other-merged', 'building-other-merged',
 'rock-merged', 'wall-other-merged', 'rug-merged']
_COCO_THING = frozenset([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79])
_COCO_CAT_ID_TO_TRAIN = {1: 0,
 2: 1,
 3: 2,
 4: 3,
 5: 4,
 6: 5,
 7: 6,
 8: 7,
 9: 8,
 10: 9,
 11: 10,
 13: 11,
 14: 12,
 15: 13,
 16: 14,
 17: 15,
 18: 16,
 19: 17,
 20: 18,
 21: 19,
 22: 20,
 23: 21,
 24: 22,
 25: 23,
 27: 24,
 28: 25,
 31: 26,
 32: 27,
 33: 28,
 34: 29,
 35: 30,
 36: 31,
 37: 32,
 38: 33,
 39: 34,
 40: 35,
 41: 36,
 42: 37,
 43: 38,
 44: 39,
 46: 40,
 47: 41,
 48: 42,
 49: 43,
 50: 44,
 51: 45,
 52: 46,
 53: 47,
 54: 48,
 55: 49,
 56: 50,
 57: 51,
 58: 52,
 59: 53,
 60: 54,
 61: 55,
 62: 56,
 63: 57,
 64: 58,
 65: 59,
 67: 60,
 70: 61,
 72: 62,
 73: 63,
 74: 64,
 75: 65,
 76: 66,
 77: 67,
 78: 68,
 79: 69,
 80: 70,
 81: 71,
 82: 72,
 84: 73,
 85: 74,
 86: 75,
 87: 76,
 88: 77,
 89: 78,
 90: 79,
 92: 80,
 93: 81,
 95: 82,
 100: 83,
 107: 84,
 109: 85,
 112: 86,
 118: 87,
 119: 88,
 122: 89,
 125: 90,
 128: 91,
 130: 92,
 133: 93,
 138: 94,
 141: 95,
 144: 96,
 145: 97,
 147: 98,
 148: 99,
 149: 100,
 151: 101,
 154: 102,
 155: 103,
 156: 104,
 159: 105,
 161: 106,
 166: 107,
 168: 108,
 171: 109,
 175: 110,
 176: 111,
 177: 112,
 178: 113,
 180: 114,
 181: 115,
 184: 116,
 185: 117,
 186: 118,
 187: 119,
 188: 120,
 189: 121,
 190: 122,
 191: 123,
 192: 124,
 193: 125,
 194: 126,
 195: 127,
 196: 128,
 197: 129,
 198: 130,
 199: 131,
 200: 132}
_COCO_VIS = [(242, 72, 72), (72, 122, 242), (171, 242, 72), (242, 72, 221),
 (72, 242, 213), (242, 164, 72), (114, 72, 242), (79, 242, 72),
 (242, 72, 129), (72, 178, 242), (228, 242, 72), (206, 72, 242),
 (72, 242, 157), (242, 107, 72), (72, 87, 242), (136, 242, 72),
 (242, 72, 186), (72, 235, 242), (242, 199, 72), (149, 72, 242),
 (72, 242, 100), (242, 72, 94), (72, 143, 242), (193, 242, 72),
 (241, 72, 242), (72, 242, 192), (242, 142, 72), (93, 72, 242),
 (101, 242, 72), (242, 72, 151), (72, 200, 242), (242, 234, 72),
 (185, 72, 242), (72, 242, 135), (242, 86, 72), (72, 108, 242),
 (158, 242, 72), (242, 72, 207), (72, 242, 227), (242, 177, 72),
 (128, 72, 242), (72, 242, 78), (242, 72, 115), (72, 165, 242),
 (214, 242, 72), (220, 72, 242), (72, 242, 170), (242, 121, 72),
 (72, 73, 242), (123, 242, 72), (242, 72, 172), (72, 222, 242),
 (242, 212, 72), (163, 72, 242), (72, 242, 113), (242, 72, 80),
 (72, 130, 242), (179, 242, 72), (242, 72, 229), (72, 242, 205),
 (242, 156, 72), (106, 72, 242), (88, 242, 72), (242, 72, 137),
 (72, 187, 242), (236, 242, 72), (198, 72, 242), (72, 242, 148),
 (242, 99, 72), (72, 95, 242), (144, 242, 72), (242, 72, 194), (72, 242, 240),
 (242, 191, 72), (141, 72, 242), (72, 242, 92), (242, 72, 102),
 (72, 152, 242), (201, 242, 72), (233, 72, 242), (72, 242, 183),
 (242, 134, 72), (85, 72, 242), (109, 242, 72), (242, 72, 159),
 (72, 208, 242), (242, 226, 72), (176, 72, 242), (72, 242, 127),
 (242, 77, 72), (72, 117, 242), (166, 242, 72), (242, 72, 216),
 (72, 242, 219), (242, 169, 72), (120, 72, 242), (74, 242, 72),
 (242, 72, 124), (72, 173, 242), (223, 242, 72), (211, 72, 242),
 (72, 242, 162), (242, 112, 72), (72, 82, 242), (131, 242, 72),
 (242, 72, 180), (72, 230, 242), (242, 204, 72), (155, 72, 242),
 (72, 242, 105), (242, 72, 89), (72, 138, 242), (188, 242, 72),
 (242, 72, 237), (72, 242, 197), (242, 147, 72), (98, 72, 242), (96, 242, 72),
 (242, 72, 145), (72, 195, 242), (242, 239, 72), (190, 72, 242),
 (72, 242, 140), (242, 91, 72), (72, 103, 242), (153, 242, 72),
 (242, 72, 202), (72, 242, 232), (242, 182, 72), (133, 72, 242),
 (72, 242, 83), (242, 72, 110), (72, 160, 242)]

# Shared nameable-colour pool for the per-image oracle protocol (ADE / COCO).
_COLOUR_POOL = [('red', (255, 0, 0)), ('green', (0, 255, 0)), ('blue', (0, 0, 255)),
 ('yellow', (255, 255, 0)), ('cyan', (0, 255, 255)),
 ('magenta', (255, 0, 255)), ('orange', (255, 140, 0)),
 ('purple', (128, 0, 255)), ('pink', (255, 105, 180)),
 ('brown', (139, 69, 19)), ('white', (255, 255, 255)),
 ('lime', (170, 255, 0)), ('teal', (0, 128, 128)), ('navy', (0, 0, 128)),
 ('maroon', (128, 0, 0)), ('olive', (128, 128, 0)), ('gold', (255, 215, 0)),
 ('turquoise', (64, 224, 208)), ('violet', (180, 80, 220)),
 ('salmon', (250, 128, 114)), ('indigo', (75, 0, 130)),
 ('crimson', (220, 20, 60)), ('forest green', (34, 139, 34)),
 ('sky blue', (135, 206, 235)), ('hot pink', (255, 20, 147)),
 ('chocolate', (210, 105, 30)), ('slate blue', (106, 90, 205)),
 ('spring green', (0, 255, 127)), ('coral', (255, 127, 80)),
 ('steel blue', (70, 130, 180)), ('dark green', (0, 100, 0)),
 ('khaki', (189, 183, 107))]


def _cityscapes() -> Palette:
    return Palette(
        name="cityscapes", classes=_CS_CLASSES, thing_train_ids=_CS_THING,
        stuff_train_ids=frozenset(range(len(_CS_CLASSES))) - _CS_THING,
        vis_colours=_CS_VIS, prompt_colours=_CS_PROMPT_COLOURS,
        label_to_train_map=_CS_LABEL_TO_TRAIN,
    )


def _ade20k() -> Palette:
    return Palette(
        name="ade20k", classes=_ADE_CLASSES, thing_train_ids=_ADE_THING,
        stuff_train_ids=frozenset(range(len(_ADE_CLASSES))) - _ADE_THING,
        vis_colours=_ADE_VIS, colour_pool=_COLOUR_POOL,
    )


def _coco() -> Palette:
    return Palette(
        name="coco", classes=_COCO_CLASSES, thing_train_ids=_COCO_THING,
        stuff_train_ids=frozenset(range(len(_COCO_CLASSES))) - _COCO_THING,
        vis_colours=_COCO_VIS, colour_pool=_COLOUR_POOL,
        cat_id_to_train=_COCO_CAT_ID_TO_TRAIN,
    )


_BUILDERS = {"cityscapes": _cityscapes, "ade20k": _ade20k, "coco": _coco}


def load(dataset: str) -> Palette:
    if dataset not in _BUILDERS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    return _BUILDERS[dataset]()
