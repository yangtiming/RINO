#!/usr/bin/env python3
"""Run a QwenImageEditPlusPipeline-compatible model on bbox-conditioned COCO records."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from diffusers import LongCatImageEditPipeline, QwenImageEditPlusPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("experiments/bbox_coco2017/smoke/manifest.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/bbox_coco2017/smoke/outputs/qwen_2511"),
    )
    parser.add_argument(
        "--results-jsonl",
        type=Path,
        default=Path("experiments/bbox_coco2017/smoke/outputs/qwen_2511/results.jsonl"),
    )
    parser.add_argument("--model-id", default="Qwen/Qwen-Image-Edit-2511")
    parser.add_argument(
        "--pipeline",
        choices=("auto", "qwen", "longcat"),
        default="auto",
        help="Diffusers pipeline class. Auto selects from the model id.",
    )
    parser.add_argument("--run-id", default="bbox_qwen_smoke")
    parser.add_argument("--cache-dir", type=Path, default=Path("hf_cache"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of modulo shards for long multi-GPU runs.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Shard id to run, using sample_index %% num_shards.",
    )
    parser.add_argument(
        "--max-new-samples",
        type=int,
        default=None,
        help="Maximum number of not-yet-completed records to generate in this invocation.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--negative-prompt", default=" ")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use diffusers CPU offload to reduce VRAM use.",
    )
    parser.add_argument(
        "--offload-mode",
        choices=("model", "sequential"),
        default="model",
        help="CPU offload strategy. Sequential uses less VRAM but is slower.",
    )
    parser.add_argument(
        "--vae-tiling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Decode with tiled VAE passes to reduce peak memory.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_condition_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    parts = path.parts
    if "experiments" in parts:
        suffix = Path(*parts[parts.index("experiments") :])
        candidate = repo_root / suffix
        if candidate.exists():
            return candidate
    return path


def successful_sample_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    completed = set()
    for row in read_manifest(path):
        if row.get("status") != "ok":
            continue
        output_path = Path(str(row.get("output_path", "")))
        if output_path.exists():
            completed.add(int(row["sample_index"]))
    return completed


def build_result(
    args: argparse.Namespace,
    record: dict[str, Any],
    sample_index: int,
    out_path: Path,
) -> dict[str, Any]:
    return {
        "run_id": args.run_id,
        "model": args.model_id,
        "sample_index": sample_index,
        "image_id": record["image_id"],
        "condition_path": record["condition_path"],
        "output_path": str(out_path),
        "prompt": record["prompt"],
        "negative_prompt": args.negative_prompt,
        "condition_label_mode": record.get("condition_label_mode"),
        "seed": args.seed + sample_index,
        "num_inference_steps": args.num_inference_steps,
        "true_cfg_scale": args.true_cfg_scale,
        "guidance_scale": args.guidance_scale,
        "vae_tiling": args.vae_tiling,
        "status": None,
        "error": None,
    }


def resolve_pipeline(args: argparse.Namespace) -> tuple[str, type]:
    pipeline_name = args.pipeline
    if pipeline_name == "auto":
        pipeline_name = "longcat" if "longcat" in args.model_id.lower() else "qwen"
    classes = {
        "qwen": QwenImageEditPlusPipeline,
        "longcat": LongCatImageEditPipeline,
    }
    return pipeline_name, classes[pipeline_name]


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("--shard-index must be in [0, num_shards)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    records = read_manifest(args.manifest)
    indexed_records = list(enumerate(records[args.start :], start=args.start))
    if args.limit is not None:
        indexed_records = indexed_records[: args.limit]
    if args.num_shards > 1:
        indexed_records = [
            (sample_index, record)
            for sample_index, record in indexed_records
            if sample_index % args.num_shards == args.shard_index
        ]
    if not indexed_records:
        raise SystemExit("No records selected.")

    completed = successful_sample_indices(args.results_jsonl)
    if completed:
        print(f"[resume] found {len(completed)} completed rows in {args.results_jsonl}", flush=True)

    to_generate = []
    for sample_index, record in indexed_records:
        image_id = record["image_id"]
        out_path = args.output_dir / f"{sample_index:05d}_{image_id}.png"
        result = build_result(args, record, sample_index, out_path)
        if sample_index in completed and not args.overwrite:
            print(f"[skip-ok] sample={sample_index} image_id={image_id}", flush=True)
            continue
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path}", flush=True)
            result["status"] = "ok"
            result["skipped_existing"] = True
            append_jsonl(args.results_jsonl, result)
            continue
        to_generate.append((sample_index, record, out_path, result))

    if not to_generate:
        print("[done] all selected records already complete", flush=True)
        return
    if args.max_new_samples is not None:
        if args.max_new_samples < 1:
            raise SystemExit("--max-new-samples must be >= 1")
        if len(to_generate) > args.max_new_samples:
            print(
                f"[chunk] limiting this invocation to {args.max_new_samples}/{len(to_generate)} pending records",
                flush=True,
            )
            to_generate = to_generate[: args.max_new_samples]

    pipeline_name, pipeline_class = resolve_pipeline(args)
    print(f"[load] {args.model_id} pipeline={pipeline_name}", flush=True)
    pipe = pipeline_class.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        cache_dir=str(args.cache_dir),
    )
    pipe.set_progress_bar_config(disable=False)
    if args.vae_tiling:
        print("[memory] enable_vae_tiling", flush=True)
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        else:
            raise RuntimeError(f"{type(pipe).__name__} does not support VAE tiling")
    if args.cpu_offload:
        device_index = 0
        if args.device.startswith("cuda:"):
            device_index = int(args.device.split(":", 1)[1])
        if args.offload_mode == "sequential":
            print(f"[device] enable_sequential_cpu_offload gpu_id={device_index}", flush=True)
            pipe.enable_sequential_cpu_offload(gpu_id=device_index)
        else:
            print(f"[device] enable_model_cpu_offload gpu_id={device_index}", flush=True)
            pipe.enable_model_cpu_offload(gpu_id=device_index)
    else:
        print(f"[device] pipe.to({args.device})", flush=True)
        pipe.to(args.device)

    for sample_index, record, out_path, result in to_generate:
        image_id = record["image_id"]

        started = time.time()
        try:
            condition_path = resolve_condition_path(args.repo_root, str(record["condition_path"]))
            condition = Image.open(condition_path).convert("RGB")
            generator = torch.Generator(device="cpu").manual_seed(args.seed + sample_index)
            print(f"[run] sample={sample_index} image_id={image_id} size={condition.size}", flush=True)
            with torch.inference_mode():
                pipeline_args = {
                    "image": condition if pipeline_name == "longcat" else [condition],
                    "prompt": record["prompt"],
                    "generator": generator,
                    "negative_prompt": args.negative_prompt,
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "num_images_per_prompt": 1,
                }
                if pipeline_name == "qwen":
                    pipeline_args["true_cfg_scale"] = args.true_cfg_scale
                output = pipe(**pipeline_args)
            output.images[0].save(out_path)
            result["status"] = "ok"
            result["elapsed_sec"] = round(time.time() - started, 3)
            print(f"[ok] {out_path} elapsed={result['elapsed_sec']}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep smoke runs moving and logged.
            result["status"] = "error"
            result["error"] = repr(exc)
            result["elapsed_sec"] = round(time.time() - started, 3)
            print(f"[error] sample={sample_index} {exc!r}", flush=True)
            append_jsonl(args.results_jsonl, result)
            raise

        append_jsonl(args.results_jsonl, result)


if __name__ == "__main__":
    main()
