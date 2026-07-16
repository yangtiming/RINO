"""Zero-shot controllable generation from RGB conditions.

Depth uses ``limingcv/MultiGen-20M_depth_eval`` directly:
    condition = control_depth, prompt = text caption.

Normal uses the same image/text split and derives a fixed RGB normal-map
condition from the provided depth map. This keeps depth and normal sweeps on the
same distribution until a dedicated normal-control benchmark is available.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))
from core import available, build_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("control-gen")

DEPTH_PROMPT = (
    "Generate a realistic RGB photo that follows the provided grayscale depth "
    "map. Preserve the spatial layout and depth ordering. Do not output a depth "
    "map. Output a natural color image. Scene description: {caption}"
)

DEPTH_PROMPT_SHORT = (
    "Generate a realistic RGB photo following the provided depth map. "
    "Scene description: {caption}"
)

DEPTH_PROMPT_SHORT_QUALITY = (
    "Generate a realistic RGB photo following the provided depth map. "
    "Scene description: {caption}, best quality, extremely detailed"
)

DEPTH_PROMPT_NO_CAPTION = (
    "Generate a realistic RGB photo that follows the provided grayscale depth "
    "map. Preserve the spatial layout and depth ordering. Do not output a depth "
    "map."
)

NORMAL_PROMPT = (
    "Generate a realistic RGB photo that follows the provided surface normal "
    "map. Preserve the 3D geometry, object shapes, and spatial layout. Do not "
    "output a normal map. Output a natural color image. Scene description: "
    "{caption}"
)

NORMAL_PROMPT_SHORT = (
    "Generate a realistic RGB photo following the provided surface normal map. "
    "Scene description: {caption}"
)

NORMAL_PROMPT_SHORT_QUALITY = (
    "Generate a realistic RGB photo following the provided surface normal map. "
    "Scene description: {caption}, best quality, extremely detailed"
)

NORMAL_PROMPT_NO_CAPTION = (
    "Generate a realistic RGB photo that follows the provided surface normal "
    "map. Preserve the 3D geometry, object shapes, and spatial layout. Do not "
    "output a normal map."
)

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return text.strip("_") or "run"


def _shard(n: int, shard_id: int, n_shards: int, limit: int | None) -> list[int]:
    idx = list(range(n))
    if limit is not None:
        idx = idx[:limit]
    return idx[shard_id::n_shards]


def depth_to_normal(depth_image: Image.Image, strength: float = 2.0) -> Image.Image:
    """Convert an RGB depth map into a deterministic RGB normal-map condition."""
    rgb = np.asarray(depth_image.convert("RGB"), dtype=np.float32) / 255.0
    z = rgb @ _LUMA
    dy, dx = np.gradient(z)
    normal = np.dstack((-dx * strength, -dy * strength, np.ones_like(z)))
    normal /= np.clip(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6, None)
    out = ((normal + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def load_dataset(split: str):
    from datasets import load_dataset

    return load_dataset("limingcv/MultiGen-20M_depth_eval", split=split)


def get_condition(row: dict, task: str) -> Image.Image:
    if task == "depth":
        return row["control_depth"].convert("RGB")
    if task == "normal":
        return depth_to_normal(row["control_depth"])
    raise ValueError(f"unknown task {task!r}")


def build_prompt(row: dict, task: str, prompt_style: str = "detailed") -> str:
    caption = str(row["text"]).strip()
    if prompt_style == "caption":
        return caption
    if task == "depth":
        templates = {
            "detailed": DEPTH_PROMPT,
            "short": DEPTH_PROMPT_SHORT,
            "short_quality": DEPTH_PROMPT_SHORT_QUALITY,
            "no_caption": DEPTH_PROMPT_NO_CAPTION,
        }
    else:
        templates = {
            "detailed": NORMAL_PROMPT,
            "short": NORMAL_PROMPT_SHORT,
            "short_quality": NORMAL_PROMPT_SHORT_QUALITY,
            "no_caption": NORMAL_PROMPT_NO_CAPTION,
        }
    template = templates[prompt_style]
    return template.format(caption=caption)


def save_sample_assets(row: dict, condition: Image.Image, run_dir: Path, name: str) -> None:
    ref_dir = run_dir / "ref"
    cond_dir = run_dir / "condition"
    ref_dir.mkdir(parents=True, exist_ok=True)
    cond_dir.mkdir(parents=True, exist_ok=True)
    row["image"].convert("RGB").save(ref_dir / f"{name}.png")
    condition.save(cond_dir / f"{name}.png")


def evaluate(model, dataset, indices: list[int], run_dir: Path, args) -> list[dict]:
    gen_dir = run_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    from tqdm.auto import tqdm

    for i in tqdm(indices, desc=f"{args.task} gen shard {args.shard_id}"):
        row = dataset[i]
        name = f"{i:06d}"
        out_path = gen_dir / f"{name}.png"
        prompt = build_prompt(row, args.task, getattr(args, "prompt_style", "detailed"))
        condition = get_condition(row, args.task)

        if not out_path.exists():
            image = condition.resize((args.resolution, args.resolution), Image.BICUBIC)
            output_resolution = getattr(args, "output_resolution", None)
            edit_kwargs = {}
            if output_resolution is not None:
                edit_kwargs["output_size"] = (output_resolution, output_resolution)
            gen = model.edit(
                image,
                prompt,
                steps=args.steps,
                true_cfg_scale=args.cfg,
                seed=args.seed + i if args.per_sample_seed else args.seed,
                **edit_kwargs,
            )
            gen.save(out_path)

        if args.save_inputs:
            save_sample_assets(row, condition, run_dir, name)

        rows.append({
            "index": i,
            "caption": str(row["text"]),
            "generated": str(out_path),
        })

    return rows


def main(default_task: str | None = None, default_output: str | Path | None = None) -> None:
    ap = argparse.ArgumentParser(description="Zero-shot RGB-condition generation")
    ap.add_argument(
        "--task",
        choices=("depth", "normal"),
        default=default_task,
        required=default_task is None,
    )
    ap.add_argument("--model", required=True, help="HF id or local checkpoint")
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--split", default="validation")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max-samples", type=int, default=64)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--negative-prompt",
        default=" ",
        help="Negative prompt passed to backends that support it.",
    )
    ap.add_argument("--per-sample-seed", action="store_true")
    ap.add_argument(
        "--prompt-style",
        choices=("detailed", "short", "short_quality", "caption", "no_caption"),
        default="detailed",
    )
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument(
        "--output-resolution",
        type=int,
        default=None,
        help="Optional generated image size. Default keeps the backend's native size.",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cpu-offload", action="store_true")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--save-inputs", action="store_true")
    args = ap.parse_args()

    model_tag = Path(args.model.rstrip("/")).name
    default_out = (
        Path(default_output)
        if default_output is not None
        else Path(__file__).resolve().parents[1] / "output"
    )
    out_root = Path(args.output) if args.output else default_out
    prompt_tag = "" if args.prompt_style == "detailed" else f"_prompt{args.prompt_style}"
    output_tag = "" if args.output_resolution is None else f"_out{args.output_resolution}"
    run_name = args.run_name or (
        f"{args.task}_{model_tag}_steps{args.steps}_cfg{args.cfg:g}"
        f"_seed{args.seed}{prompt_tag}{output_tag}"
    )
    run_dir = out_root / _slug(run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.split)
    indices = _shard(len(dataset), args.shard_id, args.n_shards, args.max_samples)
    log.info("task=%s data=%s total=%d shard=%d/%d -> %d samples",
             args.task, args.split, len(dataset), args.shard_id, args.n_shards,
             len(indices))

    build_kwargs = dict(
        model_path=args.model,
        device=args.device,
        steps=args.steps,
        true_cfg_scale=args.cfg,
        seed=args.seed,
        negative_prompt=args.negative_prompt,
    )
    # Only pass cpu_offload if the caller explicitly requested it — the
    # core/*_image_edit.py backends currently don't accept this kwarg, so
    # unconditionally forwarding it breaks --backend {qwen,firered,longcat}.
    if args.cpu_offload:
        build_kwargs["cpu_offload"] = True
    model = build_model(args.backend, **build_kwargs)

    t0 = time.time()
    rows = evaluate(model, dataset, indices, run_dir, args)
    elapsed = time.time() - t0

    shard_json = run_dir / f"results_shard{args.shard_id}.json"
    payload = {
        "meta": vars(args) | {
            "model_tag": model_tag,
            "elapsed_sec": round(elapsed, 1),
            "n_samples": len(rows),
        },
        "samples": rows,
    }
    shard_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("saved -> %s (%.1fs, %.1fs/img)", shard_json, elapsed,
             elapsed / max(len(rows), 1))


if __name__ == "__main__":
    main()
