"""Download the 30 validation parquets from limingcv/HumanArt and extract
image bytes + pose keypoints into the directory layout that our data.py
expects (matches val_json's img_path / pose_path).

After running, the full 4750-sample Human-Art val set is on disk at
$DATA_ROOT/{images,pose}/<subdir>/<scenario>/<id>.{jpg,npz}.
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np

ROOT = Path("/path/to/dataset/HumanArt")
REPO = "limingcv/HumanArt"

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

val_files = [f"data/validation-{i:05d}-of-00030.parquet" for i in range(30)]

n_img = n_pose = n_skip = 0
t0 = time.time()
for vi, vf in enumerate(val_files):
    print(f"[{vi+1}/30] {vf}", flush=True)
    p = hf_hub_download(REPO, vf, repo_type="dataset",
                        cache_dir=str(ROOT / ".cache/huggingface"))
    tbl = pq.read_table(p)
    rows = tbl.to_pylist()
    for r in rows:
        img_path_rel = r["img_path"].removeprefix("data/HumanArt/")
        img_dst = ROOT / img_path_rel
        if not img_dst.exists() or img_dst.stat().st_size == 0:
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            img_dst.write_bytes(r["image"]["bytes"])
            n_img += 1
        else:
            n_skip += 1
        pose_path_rel = (img_path_rel.replace("images/", "pose/", 1)
                         .rsplit(".", 1)[0] + ".npz")
        pose_dst = ROOT / pose_path_rel
        if not pose_dst.exists() or pose_dst.stat().st_size == 0:
            persons = []
            for kp_list in r["pose"]:
                kp = np.asarray(kp_list, dtype=np.float32)  # (17,3)
                persons.append({"keypoints": kp, "score": 1.0, "area": 0.0})
            arr = np.empty(len(persons), dtype=object)
            for k, v in enumerate(persons):
                arr[k] = v
            pose_dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pose_dst, arr_0=arr)
            n_pose += 1
    print(f"   totals: img={n_img}  pose={n_pose}  skip={n_skip}  "
          f"elapsed={time.time()-t0:.0f}s", flush=True)

print(f"\nDONE — wrote {n_img} images and {n_pose} pose npz, "
      f"skipped {n_skip} existing imgs in {time.time()-t0:.0f}s")
