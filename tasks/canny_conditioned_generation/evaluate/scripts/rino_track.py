#!/usr/bin/env python3
"""Ground-truth coverage tracker: which of the N samples actually ran.

Scans every chunk dir (<prefix>_c*) under the run root and reports, over the
full [0, N) index space, how many samples are fully generated (annotation +
all NUM_GROUPS generated images present) vs missing. Prints the missing indices
collapsed into contiguous ranges and writes coverage.json.

Run on a compute node (needs /data), e.g. via:
  srun -p debug --time 00:05:00 --mem 4G -c 2 \
    python scripts/rino_track.py --runs-root <...> --run-prefix canny_full_g4_s30 \
    --total 5000 --num-groups 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def collapse(indices: list[int]) -> list[list[int]]:
    """[1,2,3,7,8] -> [[1,3],[7,8]] (inclusive ranges)."""
    ranges: list[list[int]] = []
    for i in sorted(indices):
        if ranges and i == ranges[-1][1] + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return ranges


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--run-prefix", required=True)
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--num-groups", type=int, required=True)
    ap.add_argument("--write", default=None, help="optional path for coverage.json")
    args = ap.parse_args()

    root = Path(args.runs_root)
    done: set[int] = set()
    partial: set[int] = set()
    chunk_dirs = sorted(d for d in root.glob(f"{args.run_prefix}_c*")
                        if d.is_dir() and not d.name.endswith("_merged"))

    for cdir in chunk_dirs:
        anno_dir = cdir / "annotations"
        if not anno_dir.exists():
            continue
        for anno in anno_dir.glob("*.png"):
            if not anno.stem.isdigit():
                continue
            uid = int(anno.stem)
            ok = all((cdir / "images" / f"group_{g}" / f"{anno.stem}.png").exists()
                     for g in range(args.num_groups))
            (done if ok else partial).add(uid)

    missing = [i for i in range(args.total) if i not in done]
    partial_only = sorted(partial - done)
    miss_ranges = collapse(missing)

    summary = {
        "total": args.total,
        "done": len(done),
        "missing": len(missing),
        "partial": len(partial_only),
        "pct_done": round(100.0 * len(done) / args.total, 2),
        "chunk_dirs": len(chunk_dirs),
        "missing_ranges": miss_ranges,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "missing_ranges"},
                     indent=2))
    print(f"missing ranges ({len(miss_ranges)}): "
          f"{miss_ranges[:20]}{' ...' if len(miss_ranges) > 20 else ''}")
    out = args.write or str(root / f"{args.run_prefix}_coverage.json")
    Path(out).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"coverage written to {out}")


if __name__ == "__main__":
    main()
