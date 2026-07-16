"""Generate [input | GT | pred] visualizations from cached pred/*.npy files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm

_EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(_EVAL))

_pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_pre.add_argument("--dataset", default="cityscapes", choices=["cityscapes", "voc", "ade20k"])
_dataset, _ = _pre.parse_known_args()
import dataset as D  # noqa: E402

D.configure(_dataset.dataset)
import data  # noqa: E402
import metrics as M  # noqa: E402
from palette import CLASSES, IGNORE, VIS_COLOURS  # noqa: E402


def _colourize(train_map: np.ndarray) -> np.ndarray:
    h, w = train_map.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c, colour in enumerate(VIS_COLOURS):
        out[train_map == c] = colour
    return out


def _label_strip(img: np.ndarray, text: str) -> np.ndarray:
    bar_h = 28
    h, w = img.shape[:2]
    strip = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    strip[bar_h:] = img
    pil = Image.fromarray(strip)
    draw = ImageDraw.Draw(pil)
    draw.rectangle((0, 0, w, bar_h), fill=(32, 32, 32))
    draw.text((8, 6), text, fill=(255, 255, 255))
    return np.asarray(pil)


def _per_image_miou(pred: np.ndarray, gt: np.ndarray) -> float:
    row = M.counts(pred, gt)
    if not row:
        return float("nan")
    agg = M.aggregate([row])
    return agg["miou"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize cached segmentation preds")
    ap.add_argument("--dataset", default="cityscapes", choices=["cityscapes", "voc"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", "-o", required=True, help="Run output dir with pred/")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--indices", default=None, help="Comma-separated global indices")
    ap.add_argument("--html", action="store_true", help="Write vis/index.html gallery")
    args = ap.parse_args()
    D.configure(args.dataset)

    run_dir = Path(args.run_dir)
    pred_dir = run_dir / "pred"
    vis_dir = run_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    pairs = data.discover(args.data)
    if args.indices:
        indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
    elif args.max_samples is not None:
        indices = list(range(min(args.max_samples, len(pairs))))
    else:
        indices = sorted(int(p.stem) for p in pred_dir.glob("*.npy"))

    entries = []
    for i in tqdm(indices, desc="vis"):
        pred_path = pred_dir / f"{i:04d}.npy"
        if not pred_path.exists():
            continue
        image, gt = data.load(pairs[i])
        pred = np.load(pred_path)
        h, w = gt.shape
        miou = _per_image_miou(pred, gt)

        inp = np.asarray(image.resize((w, h), Image.BILINEAR))
        gt_rgb = _colourize(gt)
        pred_rgb = _colourize(pred)
        strip = np.concatenate([
            _label_strip(inp, "input"),
            _label_strip(gt_rgb, "GT"),
            _label_strip(pred_rgb, f"pred  mIoU={miou:.3f}"),
        ], axis=1)

        out_name = f"{i:04d}_compare.png"
        Image.fromarray(strip).save(vis_dir / out_name)
        stem = pairs[i][0].stem
        entries.append({"index": i, "file": out_name, "stem": stem, "miou": miou})

    meta = {
        "dataset": args.dataset,
        "n_vis": len(entries),
        "run_dir": str(run_dir),
    }
    (vis_dir / "manifest.json").write_text(
        json.dumps({"meta": meta, "entries": entries}, indent=2), encoding="utf-8"
    )

    if args.html and entries:
        rows = []
        for e in entries:
            rows.append(
                f'<div class="card"><img src="{e["file"]}" />'
                f'<p>{e["stem"]} &nbsp; idx={e["index"]} &nbsp; mIoU={e["miou"]:.3f}</p></div>'
            )
        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>seg vis</title>
<style>
body {{ font-family: sans-serif; background: #111; color: #eee; margin: 16px; }}
.grid {{ display: flex; flex-wrap: wrap; gap: 12px; }}
.card {{ background: #222; padding: 8px; border-radius: 8px; max-width: 100%; }}
.card img {{ max-width: 100%; height: auto; display: block; }}
.card p {{ margin: 8px 4px 0; font-size: 13px; }}
</style></head><body>
<h2>Segmentation vis ({len(entries)} images)</h2>
<div class="grid">{''.join(rows)}</div>
</body></html>"""
        (vis_dir / "index.html").write_text(html, encoding="utf-8")

    print(f"saved {len(entries)} images -> {vis_dir}")
    if args.html:
        print(f"gallery -> {vis_dir / 'index.html'}")


if __name__ == "__main__":
    main()
