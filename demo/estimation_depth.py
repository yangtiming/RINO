"""Minimal demo: zero-shot depth estimation with a frozen image-edit model.

RGB image in -> grayscale depth visualization out (near = bright, far = dark).
Decodes luminance back to a relative-depth map (saved as .npy) for downstream
use. No dataset, no metrics -- see tasks/depth_estimation/ for full evaluation.

    python demo/estimation_depth.py                     # default: skateboarder
    python demo/estimation_depth.py --image photo.jpg   # any RGB image
    python demo/estimation_depth.py --backend qwen --steps 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "tasks" / "depth_estimation" / "evaluate"))
from core import build_model  # noqa: E402
from codec import decode_depth  # noqa: E402

_DEFAULT_PROMPT = (_ROOT / "tasks" / "depth_estimation" / "evaluate" / "prompt.txt").read_text().strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(_ROOT / "demo" / "assets" / "skateboarder.jpg"),
                    help="input RGB image (default: demo/assets/skateboarder.jpg)")
    ap.add_argument("--backend", default="qwen", choices=["qwen", "firered", "longcat"])
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511",
                    help="HF id or local checkpoint dir (defaults to the qwen HF id)")
    ap.add_argument("--steps", type=int, default=12,
                    help="denoising steps; 12 is ~40-step accuracy for depth")
    ap.add_argument("--prompt", default=None, help="override the default depth prompt")
    ap.add_argument("--output", default="demo_output/depth",
                    help="where to write raw.png / pred.npy")
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGB")
    prompt = args.prompt or _DEFAULT_PROMPT

    model = build_model(args.backend, model_path=args.model, steps=args.steps)
    generated = model.edit(image, prompt)
    generated.save(out_dir / "raw.png")

    depth = decode_depth(generated, mode="luminance")
    np.save(out_dir / "pred.npy", depth.astype(np.float32))
    print(f"[demo] wrote {out_dir/'raw.png'} and {out_dir/'pred.npy'}  "
          f"(depth range: {depth.min():.3f} .. {depth.max():.3f})")


if __name__ == "__main__":
    main()
