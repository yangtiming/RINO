"""Single-image inference: (segmentation map + text) -> generated image.

The inverse of ``semantic_segmentation``. Feed the dataset's ``control_seg``
map plus the scene caption into the Qwen image-edit backend and let it paint a
photorealistic image that respects the layout.

    python infer.py --index 0
    python infer.py --index 0 1 2 5            # several specific indices
    python infer.py --index 0-9               # an inclusive range
    python infer.py --index 0-4 7 10-12       # ranges + singles mixed
    python infer.py --index 42 --data /path/to/data/Captioned_ADE20K
    python infer.py --index 9 --data /path/to/data/Captioned_COCOStuff
    python infer.py --index 7 --steps 40 --cfg 4.0 --prompt "a snowy version of this scene"
    python infer.py --index 0-4 --neg-prompt "blurry, low quality, distorted"

Outputs (under --output, default ./output/<dataset>/<model-tag>/, where <dataset>
is the data-root basename — e.g. Captioned_COCOStuff vs Captioned_ADE20K — so runs
on different datasets never overwrite each other):
    <i>_compare.png   one triptych strip: [seg map | generated | target]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_TASK_ROOT = _HERE.parent
# task lives under RINO/tasks/<task>/ - go up one more level to reach core/.
_ROOT = _TASK_ROOT.parent.parent
sys.path.insert(0, str(_ROOT))
from core import available, build_model  # noqa: E402

sys.path.insert(0, str(_HERE))
import data  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("gen-seg")

DEFAULT_DATA = "/path/to/data/Captioned_ADE20K"

#: Default HF model id per backend, used when ``--model`` is left unset so that
#: e.g. ``--backend longcat`` picks the LongCat checkpoint instead of the Qwen
#: one. Backends not listed here require an explicit ``--model``.
DEFAULT_MODEL_BY_BACKEND = {
    "qwen": "Qwen/Qwen-Image-Edit-2511",
    "longcat": "meituan-longcat/LongCat-Image-Edit",
    "firered": "FireRedTeam/FireRed-Image-Edit-1.1",
}

#: Per-backend inference defaults (``steps``, ``cfg``) used when ``--steps`` /
#: ``--cfg`` are left unset, so each model runs with the values from its own
#: reference example rather than Qwen's. LongCat-Image-Edit's README edit
#: example uses 50 steps / guidance 4.5 (the Turbo checkpoint wants ~8 / 1, so
#: pass those explicitly with --model ...-Turbo). Qwen uses 40 / 4.0.
DEFAULT_PARAMS_BY_BACKEND = {
    "qwen": {"steps": 40, "cfg": 4.0},
    "longcat": {"steps": 50, "cfg": 4.5},
    "firered": {"steps": 40, "cfg": 4.0},
}

_CAPTION_FILE_BY_DATASET = {
    "Captioned_ADE20K": "qwen35_9b_gencaptions_ade20k.json",
    "Captioned_COCOStuff": "qwen35_9b_gencaptions_cocostuff.json",
}


def build_prompt(caption: str, template_path: Path) -> str:
    template = template_path.read_text(encoding="utf-8").strip()
    return template.format(caption=caption)


def load_caption_map(data_root: str, path: str | None) -> dict[str, dict] | None:
    """Load an external per-image caption JSON, keyed by HF ``image_path``.

    Auto-resolves to ``meta_files/semantic_map/<dataset>.json`` (relative to
    this file) based on the basename of ``data_root``, e.g.:
      Captioned_ADE20K   -> meta_files/semantic_map/qwen35_9b_gencaptions_ade20k.json
      Captioned_COCOStuff -> meta_files/semantic_map/qwen35_9b_gencaptions_cocostuff.json
    Pass an explicit path to override. Returns ``None`` when no path is given
    and no auto-resolved file exists; raises if an explicit path is missing.
    """
    if path is None:
        dataset_tag = Path(data_root.rstrip("/")).name
        fname = _CAPTION_FILE_BY_DATASET.get(dataset_tag)
        if fname is None:
            return None
        cand = _TASK_ROOT / "meta_files" / "semantic_map" / fname
        if not cand.exists():
            return None
        path = str(cand)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"caption JSON not found: {p}")
    with p.open(encoding="utf-8") as fh:
        data = json.load(fh)
    log.info("loaded %d external captions from %s", len(data), p)
    return data


def parse_indices(tokens: list[str]) -> list[int]:
    """Expand a list of index tokens into a sorted, de-duplicated index list.

    Each token is either a single integer (``"7"``) or an inclusive range
    (``"0-9"`` / ``"0:9"``). Ranges may count down (``"9-0"``) too.
    """
    out: list[int] = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        sep = "-" if "-" in tok else (":" if ":" in tok else None)
        if sep:
            lo_s, hi_s = tok.split(sep, 1)
            lo, hi = int(lo_s), int(hi_s)
            step = 1 if lo <= hi else -1
            out.extend(range(lo, hi + step, step))
        else:
            out.append(int(tok))
    return sorted(dict.fromkeys(out))


def fit_size(
    size: tuple[int, int], target: int, edge: str, *, multiple: int = 16
) -> tuple[int, int]:
    """Aspect-preserving resize: fit the chosen ``edge`` to ``target``.

    ``edge='long'`` scales the longest side to ``target`` (the other side ends
    up <= target); ``edge='short'`` scales the shortest side to ``target``. The
    opposite side follows proportionally. Both sides are rounded to a multiple
    of ``multiple`` (Qwen/most diffusion pipelines need dims divisible by 16).
    """
    w, h = size
    ref = max(w, h) if edge == "long" else min(w, h)
    scale = target / ref
    nw = max(multiple, round(w * scale / multiple) * multiple)
    nh = max(multiple, round(h * scale / multiple) * multiple)
    return nw, nh


def _triptych(*images: Image.Image) -> Image.Image:
    """Concatenate images horizontally, resized to a common height."""
    height = max(im.height for im in images)
    panels = []
    for im in images:
        w = max(1, round(im.width * height / im.height))
        panels.append(np.asarray(im.resize((w, height), Image.BILINEAR)))
    return Image.fromarray(np.concatenate(panels, axis=1))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Seg-map + text -> image (single-sample debug infer)"
    )
    ap.add_argument(
        "--data",
        default=DEFAULT_DATA,
        help="dataset root (Captioned_ADE20K or Captioned_COCOStuff); its basename "
        "becomes the output subfolder",
    )
    ap.add_argument(
        "--index",
        nargs="+",
        default=["0"],
        help="one or more global val-split indices; accepts singles and inclusive "
        "ranges, e.g. --index 0 1 2  or  --index 0-9  or  --index 0-4 7 10-12",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="HF id or local ckpt dir; defaults to the chosen --backend's model "
        "(qwen -> Qwen/Qwen-Image-Edit-2511, longcat -> meituan-longcat/"
        "LongCat-Image-Edit, firered -> FireRedTeam/FireRed-Image-Edit-1.1)",
    )
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="inference steps; defaults to the backend's reference value "
        "(qwen -> 40, longcat -> 50, firered -> 40)",
    )
    ap.add_argument(
        "--cfg",
        type=float,
        default=None,
        help="guidance / true-CFG scale; defaults to the backend's reference "
        "value (qwen -> 4.0, longcat -> 4.5, firered -> 4.0)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--prompt",
        default=None,
        help="override the dataset caption with custom text",
    )
    ap.add_argument(
        "--prompt-template",
        default=str(_HERE / "prompt.txt"),
        help="instruction template; must contain a {caption} field",
    )
    ap.add_argument(
        "--no-system-prompt",
        action="store_true",
        help="skip the prompt.txt template and feed the raw data caption directly",
    )
    ap.add_argument(
        "--neg-prompt",
        "--negative-prompt",
        dest="neg_prompt",
        default=None,
        help="negative prompt fed to the model; when set, output filenames get a "
        "'_neg' tag so they don't overwrite the no-neg runs",
    )
    ap.add_argument(
        "--tag",
        default=None,
        help="extra suffix appended to output filenames, e.g. --tag detail -> "
        "00000_cfg2_step40_seed0_compare_detail.png",
    )
    ap.add_argument(
        "--seg-col", default="control_seg", help="parquet column for the control map"
    )
    ap.add_argument(
        "--caption-col",
        default="prompt",
        help="parquet column for the caption (e.g. detailed_prompt or prompt)",
    )
    ap.add_argument(
        "--ext-captions",
        nargs="?",
        const="",
        default="",
        help="use external per-image captions instead of the HF parquet caption. "
        "On by default: auto-resolves meta_files/semantic_map/<dataset>.json "
        "relative to this script; pass a path to override, or --no-ext-captions "
        "to disable. Keyed by the row's image_path.",
    )
    ap.add_argument(
        "--no-ext-captions",
        action="store_true",
        help="disable external captions and use the HF parquet caption directly",
    )
    ap.add_argument(
        "--ext-caption-type",
        default="fine-grained",
        choices=("medium", "fine-grained"),
        help="which caption variant to pull from the external JSON",
    )
    ap.add_argument(
        "--resize",
        type=int,
        default=None,
        help="target edge length (e.g. 512); omit to disable resizing entirely",
    )
    ap.add_argument(
        "--resize-edge",
        choices=("long", "short"),
        default="long",
        help="which edge --resize applies to; the other edge scales to keep aspect",
    )
    ap.add_argument(
        "--resize-where",
        choices=("input", "both"),
        default="input",
        help="resize the input only, or input + model output (request same dims)",
    )
    ap.add_argument(
        "--offload",
        choices=("auto", "on", "off"),
        default=None,
        help=(
            "CPU offload for the model: 'off' keeps the full pipeline on GPU "
            "(faster, needs ~58 GB free), 'on' forces offload, 'auto' decides "
            "by GPU memory. Default: backend's own default (auto for qwen/longcat)."
        ),
    )
    args = ap.parse_args()

    # Resolve the model id from the backend default when not given explicitly, so
    # `--backend longcat` loads LongCat rather than the Qwen default.
    if args.model is None:
        args.model = DEFAULT_MODEL_BY_BACKEND.get(args.backend)
        if args.model is None:
            ap.error(
                f"--model is required for backend {args.backend!r} "
                f"(no default registered)"
            )

    # Fill steps/cfg from the backend's own reference example when not overridden
    # (so LongCat doesn't inherit Qwen's 40/4.0). Falls back to Qwen's values for
    # any backend without an entry.
    backend_defaults = DEFAULT_PARAMS_BY_BACKEND.get(
        args.backend, DEFAULT_PARAMS_BY_BACKEND["qwen"]
    )
    if args.steps is None:
        args.steps = backend_defaults["steps"]
    if args.cfg is None:
        args.cfg = backend_defaults["cfg"]
    log.info(
        "backend=%s model=%s steps=%d cfg=%g", args.backend, args.model, args.steps, args.cfg
    )

    # Separate outputs per dataset (basename of --data) so e.g. COCOStuff and
    # ADE20K runs at the same --index never overwrite each other's PNGs.
    dataset_tag = Path(args.data.rstrip("/")).name
    out_dir = (
        Path(args.output)
        if args.output
        else _TASK_ROOT / "output" / dataset_tag / Path(args.model.rstrip("/")).name
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    indices = parse_indices(args.index)
    if not indices:
        ap.error("no valid indices parsed from --index")
    log.info("processing %d sample(s): %s", len(indices), indices)

    # External per-image captions are on by default (fine-grained). The bare/
    # default value ('') auto-resolves meta_files/semantic_map/<dataset>.json;
    # a missing auto file falls back to the HF caption, an explicit missing path
    # errors. --no-ext-captions opts out entirely.
    caption_map = None
    if not args.no_ext_captions:
        caption_map = load_caption_map(
            args.data, args.ext_captions if args.ext_captions else None
        )
        if caption_map is None:
            log.warning(
                "no external caption JSON found for this dataset; "
                "using the HF parquet caption instead"
            )

    # Build the model once and reuse it across every requested index.
    build_kw = dict(
        model_path=args.model,
        device=args.device,
        steps=args.steps,
        true_cfg_scale=args.cfg,
        seed=args.seed,
    )
    if args.offload is not None:
        build_kw["offload"] = {"auto": "auto", "on": True, "off": False}[args.offload]
    if args.neg_prompt is not None:
        build_kw["negative_prompt"] = args.neg_prompt
        log.info("negative prompt: %s", args.neg_prompt)
    model = build_model(args.backend, **build_kw)

    tag = f"cfg{args.cfg:g}_step{args.steps}_seed{args.seed}"
    if args.neg_prompt is not None:
        tag += "_neg"

    # Stream the requested rows in global-index order (each shard read once).
    for sample in data.iter_samples(
        args.data,
        indices=indices,
        seg_col=args.seg_col,
        prompt_col=args.caption_col,
    ):
        idx = sample["global_index"]
        log.info(
            "sample %d/%d  shard=%d row=%d  path=%s",
            idx,
            sample["total"],
            sample["shard"],
            sample["row"],
            sample["image_path"],
        )

        if args.prompt is not None:
            caption = args.prompt
        elif caption_map is not None:
            entry = caption_map.get(sample["image_path"])
            if entry is None:
                log.warning(
                    "no external caption for %s; falling back to HF caption",
                    sample["image_path"],
                )
                caption = sample["caption"]
            else:
                caption = (entry.get(args.ext_caption_type) or "").strip()
                if not caption:
                    log.warning(
                        "external caption type %r empty for %s; falling back",
                        args.ext_caption_type,
                        sample["image_path"],
                    )
                    caption = sample["caption"]
        else:
            caption = sample["caption"]
        if args.no_system_prompt:
            prompt = caption
        else:
            prompt = build_prompt(caption, Path(args.prompt_template))
        log.info("prompt: %s", prompt)

        edit_kw = {}
        if args.resize is not None:
            new_size = fit_size(sample["seg"].size, args.resize, args.resize_edge)
            sample["seg"] = sample["seg"].resize(new_size, Image.BILINEAR)
            if args.resize_where == "both":
                edit_kw["width"], edit_kw["height"] = new_size

        log.info("caption: %s", caption)
        log.info(
            "input seg size (W×H): %d×%d", sample["seg"].width, sample["seg"].height
        )

        gen = model.edit(sample["seg"], prompt, **edit_kw)

        log.info("generated image size (W×H): %d×%d", gen.width, gen.height)

        panels = [sample["seg"], gen]
        if sample["image"] is not None:
            panels.append(sample["image"])
        compare = _triptych(*panels)

        suffix = f"_{args.tag}" if args.tag else ""
        out_path = out_dir / f"{idx:05d}_{tag}_compare{suffix}.png"
        compare.save(out_path)
        log.info("saved -> %s", out_path)


if __name__ == "__main__":
    main()
