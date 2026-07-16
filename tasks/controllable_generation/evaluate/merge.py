"""Merge controllable-generation shard metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    samples = []
    meta = None
    for path in sorted(run_dir.glob("results_shard*.json")):
        data = json.loads(path.read_text())
        meta = meta or data.get("meta", {})
        samples.extend(data.get("samples", []))
    samples = sorted(samples, key=lambda row: row["index"])
    out = {"meta": meta | {"n_samples": len(samples)}, "samples": samples}
    (run_dir / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"merged {len(samples)} samples -> {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
