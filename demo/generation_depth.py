"""Minimal demo: depth-conditioned image generation with a frozen image-edit model.

Grayscale depth map (near = bright, far = dark) + text caption -> RGB photo
whose scene layout follows the depth. No ControlNet branch, no adapter --
the model only sees an RGB condition and text. See tasks/depth_generation/
for the full 5k-sample evaluation.

Defaults are wired to consume the estimation demo's output, so the two
scripts chain end-to-end with zero args:

    python demo/estimation_depth.py                     # -> demo_output/depth/raw.png
    python demo/generation_depth.py                     # -> demo_output/gen_depth/scene.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
from core import build_model  # noqa: E402

_DEFAULT_PROMPT_TMPL = (
    _ROOT / "tasks" / "depth_generation" / "evaluate" / "prompt.txt"
).read_text().strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", default="demo_output/depth/raw.png",
                    help="input grayscale depth map (near=bright, far=dark); "
                         "default is the estimation demo's output")
    ap.add_argument("--caption",
                    default="a young skateboarder in dark clothes and a beanie "
                            "mid-jump on a wooden ramp, chain-link fence and "
                            "baseball field behind, warm evening light",
                    help="scene description text")
    ap.add_argument("--backend", default="qwen", choices=["qwen", "firered", "longcat"])
    ap.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511",
                    help="HF id or local checkpoint dir")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0,
                    help="true CFG scale for the editor")
    ap.add_argument("--output", default="demo_output/gen_depth/scene.png")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    depth = Image.open(args.depth).convert("RGB")
    prompt = _DEFAULT_PROMPT_TMPL.format(caption=args.caption)

    model = build_model(args.backend, model_path=args.model, steps=args.steps)
    generated = model.edit(depth, prompt, true_cfg_scale=args.cfg)
    generated.save(out_path)
    print(f"[demo] wrote {out_path}")


if __name__ == "__main__":
    main()
