#!/usr/bin/env python3
"""Aggregate per-shard RINO eval outputs into a single canonical result.

Each shard ran `rino_edge_eval.py --mode all` over a disjoint index range and
wrote its own run dir (<prefix>_shardNN) with edge_results.json, metadata.jsonl,
aur_manifest.csv, and the image tree. Because uid == global dataset index, the
shards are disjoint and can be combined with zero collisions.

This script:
  * weighted-averages the per-shard condition-fidelity metrics (F1/SSIM/PSNR);
    these are per-sample means, so weighting by sample count is exact;
  * concatenates metadata.jsonl and aur_manifest.csv across shards;
  * (optionally) builds a merged run dir of symlinks so the full 5000-sample
    set is browsable in one place (useful for AUR human ranking and any later
    FID/CLIP pass).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRIC_KEYS = ["f1", "ssim", "psnr"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate sharded RINO eval outputs.")
    ap.add_argument("--runs-root", required=True,
                    help="dir containing the per-shard run dirs (…/<dataset>/<split>)")
    ap.add_argument("--run-prefix", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--num-groups", type=int, required=True)
    ap.add_argument("--build-merged", action="store_true",
                    help="also assemble a merged symlink run dir of all shards")
    args = ap.parse_args()

    root = Path(args.runs_root)
    out = root / f"{args.run_prefix}_merged"
    out.mkdir(parents=True, exist_ok=True)
    if args.build_merged:
        (out / "annotations").mkdir(exist_ok=True)
        (out / "real").mkdir(exist_ok=True)
        for g in range(args.num_groups):
            (out / "images" / f"group_{g}").mkdir(parents=True, exist_ok=True)

    agg_sums: dict[str, float] = {}
    agg_total = 0
    per_shard = []
    found = 0
    missing = []
    combined_meta: list[str] = []
    manifest_rows: list[list[str]] = []
    manifest_header = None

    def link_all(src_dir: Path, dst_dir: Path) -> None:
        if not src_dir.exists():
            return
        for f in src_dir.iterdir():
            link = dst_dir / f.name
            if not link.exists():
                link.symlink_to(f.resolve())

    # Discover chunk dirs by glob (driver names them <prefix>_c<NNNN>); fall back
    # to the legacy <prefix>_shardNN naming if no chunk dirs are present.
    chunk_dirs = sorted(d for d in root.glob(f"{args.run_prefix}_c*")
                        if d.is_dir() and d.name != f"{args.run_prefix}_merged")
    if not chunk_dirs:
        chunk_dirs = sorted(d for d in root.glob(f"{args.run_prefix}_shard*") if d.is_dir())
    print(f"discovered {len(chunk_dirs)} chunk/shard dirs under {root}")

    for sdir in chunk_dirs:
        sid = sdir.name
        if not sdir.exists():
            missing.append(sid)
            print(f"[warn] missing shard dir: {sdir}")
            continue

        er = sdir / "edge_results.json"
        if er.exists():
            d = json.loads(er.read_text())
            n = int(d.get("Number of Samples", 0) or 0)
            row = {"shard": sid, "n": n}
            for k in METRIC_KEYS:
                if k in d and d[k] is not None:
                    row[k] = d[k]
                    agg_sums[k] = agg_sums.get(k, 0.0) + d[k] * n
            agg_total += n
            per_shard.append(row)
            found += 1
        else:
            missing.append(sid)
            print(f"[warn] no edge_results.json in {sdir}")

        if args.build_merged:
            link_all(sdir / "annotations", out / "annotations")
            link_all(sdir / "real", out / "real")
            for g in range(args.num_groups):
                link_all(sdir / "images" / f"group_{g}", out / "images" / f"group_{g}")

        mp = sdir / "metadata.jsonl"
        if mp.exists():
            combined_meta.extend(
                line.rstrip("\n") for line in mp.read_text().splitlines() if line.strip()
            )

        amp = sdir / "aur_manifest.csv"
        if amp.exists():
            rows = list(csv.reader(amp.open()))
            if rows:
                if manifest_header is None:
                    manifest_header = rows[0]
                manifest_rows.extend(rows[1:])

    overall = {k: (agg_sums[k] / agg_total if agg_total else None) for k in agg_sums}
    overall["Number of Samples"] = agg_total
    overall["Number of Groups"] = args.num_groups
    overall["shards_found"] = found
    overall["shards_expected"] = args.num_shards
    overall["shards_missing"] = missing
    overall["per_shard"] = sorted(per_shard, key=lambda r: r["shard"])

    (out / "edge_results_aggregated.json").write_text(
        json.dumps(overall, indent=2, sort_keys=True) + "\n"
    )
    if combined_meta:
        (out / "metadata.jsonl").write_text("\n".join(combined_meta) + "\n")
    if manifest_header is not None:
        with (out / "aur_manifest.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(manifest_header)
            w.writerows(manifest_rows)

    summary = {k: v for k, v in overall.items() if k != "per_shard"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nAggregated results + combined manifest written to:\n  {out}")
    if missing:
        print(f"\nWARNING: {len(missing)} shard(s) missing/incomplete: {missing}")


if __name__ == "__main__":
    main()
