"""One-shot conversion of pose .npz files from object-dict format (numpy 2.x
pickled) to a plain float32 keypoints array (N_persons, 17, 3).

Needed because we extract with numpy 2.x (.venv) but eval with numpy 1.24
(hpg_mmpose env). numpy 1.x can't unpickle numpy 2.x's dtype refs.

Writes over the original file with the plain-array form. Idempotent —
if the file is already plain array, leaves it alone.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

ROOT = Path("/path/to/dataset/HumanArt/pose")
files = list(ROOT.rglob("*.npz"))
print(f"scanning {len(files)} pose npz")
n_conv = n_ok = 0
for i, p in enumerate(files):
    try:
        raw = np.load(p, allow_pickle=True)["arr_0"]
    except Exception as e:
        print(f"[{i}] {p} LOAD FAIL: {e}")
        continue
    # If already plain float array (not object), skip
    if raw.dtype != object:
        n_ok += 1
        continue
    persons = [x["keypoints"] for x in raw if isinstance(x, dict) and "keypoints" in x]
    kp = np.stack(persons).astype(np.float32) if persons else np.zeros((0, 17, 3), np.float32)
    np.savez_compressed(p, arr_0=kp)
    n_conv += 1
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(files)}  converted={n_conv}  already-plain={n_ok}")
print(f"done: converted={n_conv} already-plain={n_ok}")
