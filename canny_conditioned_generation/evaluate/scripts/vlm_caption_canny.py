#!/usr/bin/env python3
"""VLM pre-pass for the `vlm_text` baseline.

Describe each Canny edge map with a vision-language model so the text description
can REPLACE the canny image as a structural channel. Reads annotations/{uid}.png
(white edges on black, the same condition the editor sees), asks the VLM to
describe the spatial layout, and writes a {uid, desc} jsonl cache consumed by
`rino_edge_eval.py --baseline vlm_text --edge-desc-file ...`.

Uses vLLM for batched offline inference. Resume-safe: any uid already present in
the output jsonl is skipped, so a preempted/retried job just continues. Run in an
env with vLLM + a recent transformers (e.g. conda env `opd2`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Focus the description on what a Canny map actually encodes: geometry and
# placement. Explicitly forbid hallucinating appearance the edges don't carry, so
# the text channel is a faithful (if lossy) stand-in for the edge image.
INSTRUCTION = (
    "You are looking at a Canny edge map: thin white edges and contours on a "
    "solid black background. It encodes the spatial structure of a single "
    "photograph. In 2 to 4 sentences, describe the scene's spatial LAYOUT as "
    "precisely as the edges allow: where the main objects and shapes sit "
    "(left / center / right, foreground / background), their approximate size, "
    "count, and orientation, any horizon, ground, wall, or table lines, and the "
    "most prominent contours and their shape. Describe only what the edges imply "
    "about geometry and placement; do NOT invent colors, textures, lighting, or "
    "specific object identities you cannot infer from the contours alone. Be "
    "concrete about positions."
)


def load_done(out_path: Path) -> set[str]:
    done: set[str] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(str(json.loads(line)["uid"]))
                except Exception:  # noqa: BLE001
                    pass
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations-dir", required=True,
                    help="dir of {uid}.png canny maps to describe")
    ap.add_argument("--out", required=True, help="output jsonl {uid, desc}")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--gpu-mem-util", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--enforce-eager", action="store_true", default=True,
                    help="disable CUDA graphs (faster/safer startup for a one-shot "
                         "captioning job; default on)")
    ap.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    args = ap.parse_args()

    from PIL import Image
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor

    anno_dir = Path(args.annotations_dir)
    files = sorted(
        anno_dir.glob("*.png"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else 1 << 60,
    )
    if args.max_images is not None:
        files = files[: args.max_images]
    if not files:
        raise SystemExit(f"no .png annotations found in {anno_dir}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    todo = [p for p in files if p.stem not in done]
    print(f"annotations={len(files)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        print("nothing to do")
        return

    resample = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST

    processor = AutoProcessor.from_pretrained(args.model)
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": INSTRUCTION},
    ]}]
    chat_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=args.gpu_mem_util,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=args.enforce_eager,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    with out_path.open("a", encoding="utf-8") as out_f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i: i + args.batch_size]
            reqs = []
            for path in batch:
                img = Image.open(path).convert("RGB").resize(
                    (args.resolution, args.resolution), resample
                )
                reqs.append({"prompt": chat_prompt, "multi_modal_data": {"image": img}})
            outputs = llm.generate(reqs, sampling)
            preview = None
            for path, out in zip(batch, outputs):
                desc = out.outputs[0].text.strip().replace("\n", " ")
                if preview is None:
                    preview = (path.stem, desc)
                out_f.write(json.dumps({"uid": path.stem, "desc": desc},
                                       ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"[{min(i + args.batch_size, len(todo))}/{len(todo)}] wrote batch",
                  flush=True)
            if preview is not None:
                print(f"  e.g. uid={preview[0]}: {preview[1][:280]}", flush=True)

    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
