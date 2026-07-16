"""Oracle-class semantic segmentation with SAM 3 (text prompt per GT class).

Loads weights from a local directory (e.g. ModelScope download of facebook/sam3).
Saves pred/<idx>.npy in the same layout as evaluate/run.py.

Example:
  python evaluate/run_sam3.py --dataset cityscapes --data /data/Cityscapes \\
      --indices 294 --model /path/to/models/sam3
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[3]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_EVAL))

_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_pre.add_argument("--dataset", default="cityscapes", choices=["cityscapes", "voc", "ade20k"])
_dataset, _ = _pre.parse_known_args()
import dataset as D  # noqa: E402

D.configure(_dataset.dataset)
import data  # noqa: E402
import metrics as M  # noqa: E402
from palette import CLASSES, IGNORE  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("sam3")


def _load_sam3(model_dir: str, device: str):
    from transformers import Sam3Model, Sam3Processor

    model = Sam3Model.from_pretrained(model_dir).to(device)
    processor = Sam3Processor.from_pretrained(model_dir)
    model.eval()
    return model, processor


@torch.inference_mode()
def _segment_classes(
    model,
    processor,
    image: Image.Image,
    class_ids: list[int],
    class_names: list[str],
    device: str,
    *,
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    w, h = image.size
    pred = np.full((h, w), IGNORE, dtype=np.int32)
    best = np.zeros((h, w), dtype=np.float32)

    for cid, name in zip(class_ids, class_names):
        inputs = processor(images=image, text=name, return_tensors="pt").to(device)
        outputs = model(**inputs)
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        masks = results.get("masks")
        scores = results.get("scores")
        if masks is None or len(masks) == 0:
            continue
        for mask, score in zip(masks, scores):
            s = float(score.item() if hasattr(score, "item") else score)
            if s < threshold:
                continue
            m = mask.cpu().numpy().astype(bool)
            if m.shape != (h, w):
                m = np.asarray(
                    Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
                ) > 0
            update = m & (s >= best)
            pred[update] = cid
            best[update] = s
    return pred


def _parse_indices(spec: str | None, indices_file: Path | None) -> list[int] | None:
    if indices_file:
        payload = json.loads(indices_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "indices" in payload:
            return list(payload["indices"])
        if isinstance(payload, list):
            return payload
        raise ValueError(f"unsupported indices file: {indices_file}")
    if not spec:
        return None
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cityscapes", choices=["cityscapes", "voc", "ade20k"])
    ap.add_argument("--data", required=True, help="dataset root")
    ap.add_argument("--model", default="/path/to/sam3", help="local SAM3 checkpoint dir")
    ap.add_argument("--output", default=None, help="output dir (default output/SAM3_<dataset>)")
    ap.add_argument("--indices", default=None, help="comma-separated sample indices")
    ap.add_argument("--indices-file", type=Path, default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    D.configure(args.dataset)
    importlib_data = __import__("data")
    pairs = importlib_data.discover(args.data)
    indices = _parse_indices(args.indices, args.indices_file)
    if indices is None:
        indices = list(range(len(pairs)))
        if args.max_samples:
            indices = indices[: args.max_samples]

    out_dir = Path(args.output) if args.output else _EVAL.parent / "output" / f"SAM3_{args.dataset}"
    pred_dir = out_dir / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)

    weight = Path(args.model) / "model.safetensors"
    if not weight.is_file():
        raise FileNotFoundError(
            f"missing {weight}; download from ModelScope: "
            "snapshot_download('facebook/sam3', local_dir='/path/to/models/sam3')"
        )

    log.info("loading SAM3 from %s", args.model)
    model, processor = _load_sam3(args.model, args.device)
    rows = []
    t0 = time.time()

    for i, idx in enumerate(indices):
        image, gt = importlib_data.load(pairs[idx])
        present = sorted(int(c) for c in np.unique(gt) if c != IGNORE)
        class_ids = present
        class_names = [CLASSES[c] for c in present]
        pred = _segment_classes(
            model,
            processor,
            image,
            class_ids,
            class_names,
            args.device,
            threshold=args.threshold,
            mask_threshold=args.mask_threshold,
        )
        np.save(pred_dir / f"{idx:04d}.npy", pred)
        row = M.counts(pred, gt)
        if row:
            rows.append(row)
        if (i + 1) % 10 == 0 or i + 1 == len(indices):
            log.info("processed %d / %d", i + 1, len(indices))

    seg = M.aggregate(rows) if rows else {}
    meta = {
        "model": args.model,
        "backend": "sam3",
        "dataset": args.dataset,
        "data": str(args.data),
        "n_samples": len(indices),
        "indices": indices,
        "threshold": args.threshold,
        "mask_threshold": args.mask_threshold,
        "elapsed_sec": round(time.time() - t0, 1),
        "oracle_classes": True,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"segmentation": seg, "meta": meta}, indent=2),
        encoding="utf-8",
    )
    log.info("saved %s  mIoU=%.4f", out_dir / "results.json", seg.get("miou", float("nan")))


if __name__ == "__main__":
    main()
