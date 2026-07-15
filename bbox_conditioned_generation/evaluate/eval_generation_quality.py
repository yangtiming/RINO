#!/usr/bin/env python3
"""Evaluate FID, KID, and CLIPScore for generated images."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generation-results-jsonl", type=Path, required=True)
    parser.add_argument("--coco-val-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--clip-details-jsonl", type=Path)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fid-image-size", type=int, default=299)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=1000)
    parser.add_argument("--skip-fid-kid", action="store_true")
    parser.add_argument("--skip-clip", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
    return rows


def collect_pairs(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest_rows = {
        int(row["sample_index"]): row for row in read_jsonl(args.manifest)
    }
    result_rows: dict[int, dict[str, Any]] = {}
    for row in read_jsonl(args.generation_results_jsonl):
        if row.get("status") == "ok":
            result_rows[int(row["sample_index"])] = row

    missing = sorted(set(manifest_rows) - set(result_rows))
    extra = sorted(set(result_rows) - set(manifest_rows))
    if missing or extra:
        raise ValueError(
            f"Manifest/result mismatch: {len(missing)} missing and {len(extra)} extra "
            f"sample indices. First missing={missing[:5]}, first extra={extra[:5]}"
        )

    pairs = []
    for sample_index in sorted(manifest_rows):
        manifest_row = manifest_rows[sample_index]
        result_row = result_rows[sample_index]
        generated_path = Path(result_row["output_path"])
        if not generated_path.is_absolute():
            generated_path = args.repo_root / generated_path
        real_path = args.coco_val_dir / manifest_row["file_name"]
        if not generated_path.is_file():
            raise FileNotFoundError(f"Missing generated image: {generated_path}")
        if not real_path.is_file():
            raise FileNotFoundError(f"Missing real image: {real_path}")
        if int(manifest_row["image_id"]) != int(result_row["image_id"]):
            raise ValueError(f"image_id mismatch for sample {sample_index}")
        pairs.append(
            {
                "sample_index": sample_index,
                "image_id": int(manifest_row["image_id"]),
                "caption": manifest_row["caption"],
                "generated_path": generated_path,
                "real_path": real_path,
            }
        )
    return pairs


def resize_for_fid(source_path: Path, output_path: Path, image_size: int) -> None:
    if output_path.is_symlink():
        output_path.unlink()
    if output_path.is_file():
        try:
            with Image.open(output_path) as existing:
                if existing.size == (image_size, image_size):
                    return
        except OSError:
            pass
    with Image.open(source_path) as image:
        image = image.convert("RGB")
        image = image.resize(
            (image_size, image_size), resample=Image.Resampling.BICUBIC
        )
        image.save(output_path, format="PNG")


def prepare_image_dirs(
    args: argparse.Namespace, pairs: list[dict[str, Any]], work_dir: Path
) -> tuple[Path, Path]:
    generated_dir = work_dir / "generated"
    real_dir = work_dir / "real"
    generated_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    expected_names = set()
    for pair in pairs:
        stem = f"{pair['sample_index']:05d}"
        generated_name = f"{stem}.png"
        real_name = f"{stem}.png"
        expected_names.update({("generated", generated_name), ("real", real_name)})
        resize_for_fid(
            pair["generated_path"],
            generated_dir / generated_name,
            args.fid_image_size,
        )
        resize_for_fid(
            pair["real_path"], real_dir / real_name, args.fid_image_size
        )

    for directory_name, directory in (("generated", generated_dir), ("real", real_dir)):
        for path in directory.iterdir():
            if (directory_name, path.name) not in expected_names:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
    return generated_dir, real_dir


def evaluate_fid_kid(
    args: argparse.Namespace, generated_dir: Path, real_dir: Path, count: int
) -> dict[str, Any]:
    from torch_fidelity import calculate_metrics

    subset_size = min(args.kid_subset_size, count)
    metrics = calculate_metrics(
        input1=str(generated_dir),
        input2=str(real_dir),
        cuda=args.device.startswith("cuda"),
        batch_size=args.batch_size,
        isc=False,
        fid=True,
        kid=True,
        kid_subsets=args.kid_subsets,
        kid_subset_size=subset_size,
        rng_seed=2020,
        verbose=True,
    )
    return {
        "implementation": "torch-fidelity",
        "implementation_version": importlib.metadata.version("torch-fidelity"),
        "feature_extractor": "inception-v3-compat",
        "feature_layer": "2048",
        "input_resize": (
            f"{args.fid_image_size}x{args.fid_image_size} RGB, PIL bicubic"
        ),
        "sample_count": count,
        "fid": float(metrics["frechet_inception_distance"]),
        "kid_mean": float(metrics["kernel_inception_distance_mean"]),
        "kid_std": float(metrics["kernel_inception_distance_std"]),
        "kid_subsets": args.kid_subsets,
        "kid_subset_size": subset_size,
        "rng_seed": 2020,
    }


def evaluate_clipscore(
    args: argparse.Namespace, pairs: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from transformers import AutoProcessor, CLIPModel

    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.clip_model, use_fast=False)
    all_cosines: list[float] = []
    detail_rows: list[dict[str, Any]] = []

    for start in range(0, len(pairs), args.batch_size):
        batch = pairs[start : start + args.batch_size]
        images = []
        for pair in batch:
            with Image.open(pair["generated_path"]) as image:
                images.append(image.convert("RGB"))
        inputs = processor(
            text=[pair["caption"] for pair in batch],
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            image_features = model.get_image_features(
                pixel_values=inputs["pixel_values"]
            )
            text_features = model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.pooler_output
            if not isinstance(text_features, torch.Tensor):
                text_features = text_features.pooler_output
            image_features = image_features / image_features.norm(
                dim=-1, keepdim=True
            )
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            cosines = (image_features * text_features).sum(dim=-1).float().cpu()

        for pair, cosine in zip(batch, cosines.tolist()):
            score = 2.5 * max(cosine, 0.0)
            all_cosines.append(cosine)
            detail_rows.append(
                {
                    "sample_index": pair["sample_index"],
                    "image_id": pair["image_id"],
                    "caption": pair["caption"],
                    "cosine_similarity": cosine,
                    "clipscore": score,
                }
            )
        print(f"CLIPScore: {min(start + len(batch), len(pairs))}/{len(pairs)}")

    cosines_array = np.asarray(all_cosines, dtype=np.float64)
    scores_array = 2.5 * np.maximum(cosines_array, 0.0)
    summary = {
        "implementation": "transformers.CLIPModel",
        "implementation_version": importlib.metadata.version("transformers"),
        "checkpoint": args.clip_model,
        "image_processor": "slow (use_fast=False)",
        "text": "COCO caption from the evaluation manifest",
        "sample_count": len(pairs),
        "definition": "mean(2.5 * max(cosine_similarity, 0))",
        "clipscore_mean": float(scores_array.mean()),
        "clipscore_std": float(scores_array.std(ddof=0)),
        "cosine_similarity_mean": float(cosines_array.mean()),
        "cosine_similarity_std": float(cosines_array.std(ddof=0)),
        "cosine_similarity_min": float(cosines_array.min()),
        "cosine_similarity_max": float(cosines_array.max()),
    }
    return summary, detail_rows


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        temporary_path = Path(handle.name)
    temporary_path.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
        temporary_path = Path(handle.name)
    temporary_path.replace(path)


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    pairs = collect_pairs(args)
    print(f"Validated {len(pairs)} matched generated/real image pairs")

    summary: dict[str, Any] = {
        "manifest": str(args.manifest),
        "generation_results_jsonl": str(args.generation_results_jsonl),
        "sample_count": len(pairs),
    }
    if args.skip_fid_kid and args.output_json.is_file():
        with args.output_json.open(encoding="utf-8") as handle:
            existing_summary = json.load(handle)
        if "fid_kid" in existing_summary:
            summary["fid_kid"] = existing_summary["fid_kid"]
    if not args.skip_fid_kid:
        generated_dir, real_dir = prepare_image_dirs(args, pairs, args.work_dir)
        summary["fid_kid"] = evaluate_fid_kid(
            args, generated_dir, real_dir, len(pairs)
        )
        atomic_write_json(args.output_json, summary)
    if not args.skip_clip:
        clip_summary, detail_rows = evaluate_clipscore(args, pairs)
        summary["clipscore"] = clip_summary
        if args.clip_details_jsonl:
            write_jsonl(args.clip_details_jsonl, detail_rows)

    atomic_write_json(args.output_json, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
