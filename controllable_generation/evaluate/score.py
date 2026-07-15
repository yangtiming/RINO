"""Score one controllable-generation run.

Fast metrics:
    FID/KID against the reference images saved by the runner.
    CLIPScore against the captions saved in results.json.

Optional condition proxy:
    Re-estimate depth from generated RGB images with a fixed depth model.
    Depth task: compare estimated depth to the input depth condition.
    Normal task: convert estimated depth to normals and compare to the input
    normal condition. This is a proxy until a dedicated normal-control eval set
    with native normal annotations is available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def read_results(run_dir: Path) -> dict:
    merged = run_dir / "results.json"
    if merged.exists():
        return json.loads(merged.read_text())
    samples = []
    meta = None
    for path in sorted(run_dir.glob("results_shard*.json")):
        data = json.loads(path.read_text())
        meta = meta or data.get("meta", {})
        samples.extend(data.get("samples", []))
    return {"meta": meta or {}, "samples": sorted(samples, key=lambda r: r["index"])}


def shard_samples(samples: list[dict], shard_id: int, n_shards: int) -> list[dict]:
    if n_shards < 1:
        raise ValueError("--sample-n-shards must be >= 1")
    if shard_id < 0 or shard_id >= n_shards:
        raise ValueError("--sample-shard-id must be in [0, sample_n_shards)")
    return samples[shard_id::n_shards]


def luma(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    return rgb @ _LUMA


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(x, [1, 99])
    return np.clip((x - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    r = spearmanr(a.reshape(-1), b.reshape(-1), nan_policy="omit").statistic
    return float(r) if np.isfinite(r) else float("nan")


def affine_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred.reshape(-1).astype(np.float64)
    t = target.reshape(-1).astype(np.float64)
    valid = np.isfinite(p) & np.isfinite(t)
    if valid.sum() < 10:
        return float("nan")
    a, b = np.linalg.lstsq(
        np.stack([p[valid], np.ones(valid.sum())], axis=1), t[valid], rcond=None
    )[0]
    aligned = pred * a + b
    return float(np.sqrt(np.mean((aligned[valid.reshape(pred.shape)] - target[valid.reshape(pred.shape)]) ** 2)))


def normal_from_depth(depth: np.ndarray, strength: float = 2.0) -> np.ndarray:
    z = minmax(depth)
    dy, dx = np.gradient(z)
    normal = np.dstack((-dx * strength, -dy * strength, np.ones_like(z)))
    normal /= np.clip(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6, None)
    return normal


def decode_normal(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    normal = rgb * 2.0 - 1.0
    normal /= np.clip(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6, None)
    return normal


def angular_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    cos = np.clip(np.sum(pred * target, axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos)).reshape(-1)
    return {
        "normal_mean": float(np.mean(ang)),
        "normal_median": float(np.median(ang)),
        "normal_rmse": float(np.sqrt(np.mean(ang ** 2))),
        "normal_a11.25": float(np.mean(ang < 11.25)),
        "normal_a22.5": float(np.mean(ang < 22.5)),
        "normal_a30": float(np.mean(ang < 30.0)),
    }


def score_fid_kid(run_dir: Path, device: str) -> dict[str, float]:
    from cleanfid import fid

    gen_dir = run_dir / "generated"
    ref_dir = run_dir / "ref"
    out = {}
    if gen_dir.is_dir() and ref_dir.is_dir():
        out["fid"] = float(fid.compute_fid(str(gen_dir), str(ref_dir), device=device))
        try:
            out["kid"] = float(fid.compute_kid(str(gen_dir), str(ref_dir), device=device))
        except Exception as exc:
            out["kid_error"] = str(exc)
    return out


def score_clip(
    samples: list[dict],
    device: str,
    batch_size: int,
    model_id: str,
) -> dict[str, float]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    def as_tensor(features):
        if torch.is_tensor(features):
            return features
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            value = getattr(features, attr, None)
            if value is not None:
                return value
        if isinstance(features, (tuple, list)) and features:
            return features[0]
        raise TypeError(f"unsupported CLIP feature output: {type(features)!r}")

    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            images = [Image.open(row["generated"]).convert("RGB") for row in batch]
            texts = [row["caption"] for row in batch]
            inputs = processor(text=texts, images=images, return_tensors="pt",
                               padding=True, truncation=True).to(device)
            image_features = as_tensor(model.get_image_features(pixel_values=inputs["pixel_values"]))
            text_features = as_tensor(model.get_text_features(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            scores.extend((image_features * text_features).sum(dim=-1).clamp_min(0).cpu().numpy() * 100.0)
    return {"clip_score": float(np.mean(scores)) if scores else float("nan")}


def build_depth_pipeline(model_id: str, device: str):
    from transformers import pipeline

    device_id = 0 if device.startswith("cuda") else -1
    return pipeline("depth-estimation", model=model_id, device=device_id)


def estimate_depth(pipe, image_path: Path, size: tuple[int, int]) -> np.ndarray:
    out = pipe(Image.open(image_path).convert("RGB"))
    depth = out["depth"] if isinstance(out, dict) else out
    if isinstance(depth, Image.Image):
        return luma_from_image(depth.convert("RGB").resize(size, Image.BILINEAR))
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    image = Image.fromarray(minmax(arr) * 255.0).convert("L").resize(size, Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def luma_from_image(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return rgb @ _LUMA


def score_condition_proxy(
    run_dir: Path,
    samples: list[dict],
    task: str,
    depth_model: str,
    device: str,
) -> dict[str, float]:
    pipe = build_depth_pipeline(depth_model, device)
    rows = []
    for row in samples:
        name = f"{row['index']:06d}.png"
        gen_path = Path(row["generated"])
        cond_path = run_dir / "condition" / name
        if not gen_path.exists() or not cond_path.exists():
            continue
        size = Image.open(cond_path).size
        pred_depth = minmax(estimate_depth(pipe, gen_path, size))
        if task == "depth":
            target = minmax(luma(cond_path, size))
            rows.append({
                "depth_spearman": spearman(pred_depth, target),
                "depth_affine_rmse": affine_rmse(pred_depth, target),
                "depth_rmse_255": float(
                    np.sqrt(np.mean(((pred_depth - target) * 255.0) ** 2))
                ),
            })
        else:
            rows.append(angular_metrics(normal_from_depth(pred_depth), decode_normal(cond_path, size)))

    if not rows:
        return {}
    return {key: float(np.nanmean([row[key] for row in rows])) for key in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Score one controllable generation run")
    ap.add_argument("run_dir")
    ap.add_argument("--metrics", nargs="+", default=["fid", "kid", "clip"],
                    choices=["fid", "kid", "clip", "condition"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--depth-model", default="Intel/dpt-large")
    ap.add_argument("--sample-shard-id", type=int, default=0)
    ap.add_argument("--sample-n-shards", type=int, default=1)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    if args.sample_n_shards > 1 and (
        "fid" in args.metrics or "kid" in args.metrics
    ):
        raise SystemExit("FID/KID must be computed on the full image directory")

    run_dir = Path(args.run_dir)
    data = read_results(run_dir)
    all_samples = data.get("samples", [])
    samples = shard_samples(all_samples, args.sample_shard_id, args.sample_n_shards)
    task = data.get("meta", {}).get("task") or run_dir.name.split("_", 1)[0]

    score_path = args.output if args.output is not None else run_dir / "scores.json"
    score_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(score_path.read_text()) if score_path.exists() else {}
    scores = existing.get("scores", {})
    scores["n_samples"] = len(samples)
    scores["total_samples"] = len(all_samples)
    if args.sample_n_shards > 1:
        scores["sample_shard_id"] = args.sample_shard_id
        scores["sample_n_shards"] = args.sample_n_shards
    if "fid" in args.metrics or "kid" in args.metrics:
        scores.update(score_fid_kid(run_dir, args.device))
    score_meta = existing.get("score_meta", {})
    if "clip" in args.metrics:
        scores.update(score_clip(samples, args.device, args.batch_size, args.clip_model))
        score_meta["clip_model"] = args.clip_model
    if "condition" in args.metrics:
        scores.update(score_condition_proxy(
            run_dir, samples, task, args.depth_model, args.device
        ))

    payload = {
        "meta": data.get("meta", existing.get("meta", {})),
        "score_meta": score_meta,
        "scores": scores,
    }
    score_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
