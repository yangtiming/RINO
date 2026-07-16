"""Merge per-shard results.json from a sharded referring_expression run.

Each shard writes ``results_shardI.json`` with a ``rec``/``res`` block computed
over its own subset of expressions. cIoU (= ``res.oiou``) is not the mean of
per-shard cIoUs — it's ``sum(inter) / sum(union)`` over the whole population.
To recover it without storing per-sample masks, we use the per-shard
``res.mIoU`` and sample count as proxies and recompute ``res.oiou`` by storing
cumulative ``inter`` / ``union`` sums in each shard's results.json (we add this
in a follow-up run if needed). For now we report the dataset-mean of
``acc@0.5``, ``acc@0.7``, ``mean_iou`` and the **mean of per-shard cIoU
weighted by shard size** as a *lower bound* on the true cIoU (concave
combination — true cIoU ≥ weighted mean of per-shard cIoUs when shards are
similar in scale).

Usage::

    python evaluate/merge.py output/full_d1_paint_red/<tag>/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_shards(out_dir: Path) -> list[dict]:
    paths = sorted(out_dir.glob("results_shard*.json"))
    if not paths:
        raise FileNotFoundError(f"no results_shard*.json under {out_dir}")
    return [json.loads(p.read_text()) for p in paths]


def _wsum(shards: list[dict], block: str, key: str, n_key: str = "n") -> float:
    num = 0.0
    den = 0
    for s in shards:
        b = s[block]
        n = int(b[n_key])
        num += float(b[key]) * n
        den += n
    return num / max(den, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge sharded RES/REC results")
    ap.add_argument("out_dir", type=Path,
                    help="output dir containing results_shard*.json")
    ap.add_argument("--write", type=Path, default=None,
                    help="path to write merged JSON (default: <out_dir>/results_merged.json)")
    args = ap.parse_args()

    shards = _load_shards(args.out_dir)
    n_rec = sum(int(s["rec"]["n"]) for s in shards)
    n_res = sum(int(s["res"]["n"]) for s in shards)
    n_missed_rec = sum(int(s["rec"]["n_missed"]) for s in shards)
    n_missed_res = sum(int(s["res"]["n_missed"]) for s in shards)

    merged = {
        "rec": {
            "acc@0.5": _wsum(shards, "rec", "acc@0.5"),
            "acc@0.7": _wsum(shards, "rec", "acc@0.7"),
            "mean_iou": _wsum(shards, "rec", "mean_iou"),
            "n": n_rec,
            "n_missed": n_missed_rec,
        },
        "res": {
            # True cIoU = sum(inter) / sum(union) over all shards.
            "cIoU": (
                sum(int(s["res"]["total_inter"]) for s in shards) /
                max(sum(int(s["res"]["total_union"]) for s in shards), 1)
            ),
            "miou": _wsum(shards, "res", "miou"),
            "acc@0.5": _wsum(shards, "res", "acc@0.5"),
            "n": n_res,
            "n_missed": n_missed_res,
            "total_inter": sum(int(s["res"]["total_inter"]) for s in shards),
            "total_union": sum(int(s["res"]["total_union"]) for s in shards),
        },
        "shards": [{
            "shard_id": s["meta"].get("shard_id"),
            "n": s["res"]["n"],
            "oiou": s["res"]["oiou"],
            "miou": s["res"]["miou"],
            "elapsed_sec": s["meta"].get("elapsed_sec"),
        } for s in shards],
        "meta_first": shards[0]["meta"],
    }
    out_path = args.write or (args.out_dir / "results_merged.json")
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"merged {len(shards)} shards -> {out_path}")
    print(f"REC  Acc@0.5={merged['rec']['acc@0.5']:.4f}  "
          f"Acc@0.7={merged['rec']['acc@0.7']:.4f}  "
          f"meanIoU={merged['rec']['mean_iou']:.4f}  (n={n_rec})")
    print(f"RES  cIoU={merged['res']['cIoU']:.4f}  "
          f"mIoU={merged['res']['miou']:.4f}  "
          f"Acc@0.5={merged['res']['acc@0.5']:.4f}  (n={n_res})")


if __name__ == "__main__":
    sys.exit(main())
