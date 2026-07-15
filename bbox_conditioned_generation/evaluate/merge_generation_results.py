#!/usr/bin/env python3
"""Merge sharded generation JSONL files into one de-duplicated results file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--keep-status",
        nargs="+",
        default=["ok"],
        help="Statuses to keep in the merged file.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    keep_status = set(args.keep_status)
    by_index: dict[int, dict[str, Any]] = {}

    for path in args.inputs:
        for row in read_jsonl(path):
            if row.get("status") not in keep_status:
                continue
            sample_index = int(row["sample_index"])
            by_index[sample_index] = row

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for sample_index in sorted(by_index):
            handle.write(json.dumps(by_index[sample_index], ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "output": str(args.output),
                "num_inputs": len(args.inputs),
                "num_rows": len(by_index),
                "first_sample_index": min(by_index) if by_index else None,
                "last_sample_index": max(by_index) if by_index else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
