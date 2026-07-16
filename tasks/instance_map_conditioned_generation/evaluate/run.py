"""Single-image instance-layout -> generated image (Qwen-Image-Edit-2511).

The InstanceDiffusion-eval analogue of ``gen_semantic_segmentation/infer.py``:
read the *same* custom COCO val2017 annotations the eval uses, paint each
instance's mask in a distinct color into a control map, feed
``(control map + caption + object list)`` into the Qwen image-edit backend, and
let it repaint a photorealistic image that respects the instance layout.

    python instance_infer.py --index 0
    python instance_infer.py --index 0 1 2 5          # several specific indices
    python instance_infer.py --index 0-9              # an inclusive range
    python instance_infer.py --index 0-4 7 10-12      # ranges + singles mixed
    python instance_infer.py --index 0-4 --style box  # box outlines instead of masks
    python instance_infer.py --index 0-4 --style mask box                # both, overlaid on one map
    python instance_infer.py --index 0-4 --style mask box --combine no    # both, as two separate inputs
    python instance_infer.py --index 0-4 --draw-labels  # write class names on map
    python instance_infer.py --index 0-4 --resolution 1024      # generate at 1024x1024
    python instance_infer.py --index 0-4 --resolution original  # original aspect, long edge 512
    python instance_infer.py --index 0-4 --resolution native    # full native COCO pixels
    python instance_infer.py --index 0-4 --ext-captions caps.json                       # richer caption from JSON
    python instance_infer.py --index 0-4 --ext-captions caps.json --ext-caption-type medium
    python instance_infer.py --index 0-4 --run-tag v2   # tag the run folder

Run it with the Qwen env (has diffusers + the QwenImageEditPlusPipeline):
    /path/to/venv/bin/python instance_infer.py --index 0-4

Outputs go to a self-describing run dir whose name encodes every knob
(style, combine/separate, cfg, steps, seed, bg, labels, neg, ... + --run-tag):
    output/<model-tag>/<run-name>/<file_name-stem>_compare.png   triptych: [control(s) | generated | GT]
    output/<model-tag>/<run-name>/generated/<file_name>.jpg   (with --save-gen)
so STAGE=score in eval_coco_mask.sh can score the generated/ folder directly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_TASK_ROOT = _HERE.parent
# core/ lives at the RINO repo root, three levels up from here
# (RINO/tasks/<task>/evaluate/ -> RINO/).
_ONEVISION = _TASK_ROOT.parent.parent
sys.path.insert(0, str(_ONEVISION))
from core import available, build_model  # noqa: E402

sys.path.insert(0, str(_HERE))
import instance_data  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("qwen-instance")

# Custom 512x512 COCO val2017 annotations (the same files eval_local.py consumes).
# Point straight at the SSD copies so this folder runs standalone, independent of
# the InstanceDiffusion repo's symlinks.
DEFAULT_ANN = "/path/to/data/coco2017/annotations/instances_val2017.json"
DEFAULT_CAP = "/path/to/data/coco2017/annotations/captions_val2017.json"
DEFAULT_IMG_DIR = "/path/to/data/coco2017/images/val2017"
# Original (un-squished) COCO dims, for --resolution original (aspect restore).
DEFAULT_ORIG_ANN = "/path/to/data/coco2017/annotations/instances_val2017.json"

# Default HF checkpoint per backend, so `--backend longcat` alone picks the right
# weights (no need to also pass a matching --model). Override with --model to load
# a local dir / different checkpoint.
BACKEND_DEFAULT_MODEL = {
    "qwen": "Qwen/Qwen-Image-Edit-2511",
    "firered": "FireRedTeam/FireRed-Image-Edit-1.1",
    "longcat": "meituan-longcat/LongCat-Image-Edit",
}


def build_prompt(caption: str, objects: str, template_path: Path) -> str:
    template = template_path.read_text(encoding="utf-8").strip()
    return template.format(caption=caption or "a natural scene", objects=objects)


def load_caption_map(path: str) -> dict[str, dict]:
    """Load an external per-image caption JSON, keyed by COCO ``file_name``.

    The file maps each image's val2017 file name (e.g. ``000000006040.jpg``) to a
    dict of caption variants (``{"medium": ..., "fine-grained": ...}``), so the
    prompt can use a richer description than the terse COCO caption. Mirrors the
    ``--ext-captions`` mechanism in ``gen_semantic_segmentation/infer.py``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"caption JSON not found: {p}")
    with p.open(encoding="utf-8") as fh:
        data = json.load(fh)
    log.info("loaded %d external captions from %s", len(data), p)
    return data


def parse_indices(tokens: list[str]) -> list[int]:
    """Expand index tokens into a sorted, de-duplicated list (singles + ranges)."""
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


def _triptych(*images: Image.Image) -> Image.Image:
    """Concatenate images horizontally, resized to a common height."""
    height = max(im.height for im in images)
    panels = []
    for im in images:
        w = max(1, round(im.width * height / im.height))
        panels.append(np.asarray(im.resize((w, height), Image.BILINEAR)))
    return Image.fromarray(np.concatenate(panels, axis=1))


def _fmt_dur(seconds: float) -> str:
    """Compact h/m/s, e.g. 3725 -> '1h2m', 95 -> '1m35s', 8 -> '8s'."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h{m}m"
    if m:
        return f"{m}m{sec}s"
    return f"{sec}s"


def _remaining_eta(generated: int, remaining: int, t_start: float) -> str | None:
    """Estimate wall-clock time left from average time per generated image."""
    if generated <= 0 or remaining <= 0:
        return None
    avg = (time.monotonic() - t_start) / generated
    return _fmt_dur(avg * remaining)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Instance-layout map + text -> image (single-sample debug infer)"
    )
    ap.add_argument("--ann", default=DEFAULT_ANN, help="custom COCO instances json")
    ap.add_argument("--captions", default=DEFAULT_CAP, help="COCO captions json")
    ap.add_argument(
        "--image-dir",
        default=DEFAULT_IMG_DIR,
        help="original val2017 images (for the GT panel); '' to skip",
    )
    ap.add_argument(
        "--index",
        nargs="+",
        default=None,
        help="global val indices (same order as eval_local.py's sorted image ids); "
        "singles + inclusive ranges, e.g. --index 0 1 2  or  0-9  or  0-4 7 10-12. "
        "Omit to process ALL val images (then sharded by --n-shards/--shard-id).",
    )
    ap.add_argument(
        "--n-shards",
        type=int,
        default=1,
        help="total number of shards across ALL machines x GPUs. The full index "
        "list is split round-robin (stride) into this many shards; this process "
        "handles shard --shard-id. Combine node and GPU sharding by setting "
        "n-shards = num_nodes * gpus_per_node.",
    )
    ap.add_argument(
        "--shard-id",
        type=int,
        default=0,
        help="which shard (0..n_shards-1) this process handles (stride slice).",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="with --save-gen, skip samples whose generated/<file_name> already "
        "exists (resume a partial run without recomputing).",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="checkpoint (HF id or local dir). Default: the backend's own "
        "default checkpoint (see --backend). Set to load a specific ckpt.",
    )
    ap.add_argument("--backend", default="qwen", choices=available())
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--style",
        nargs="+",
        choices=("mask", "box"),
        default=["mask"],
        help="control map style(s): 'mask' filled instance masks, 'box' outlines. "
        "Pass several (e.g. --style mask box) to use both; see --combine.",
    )
    ap.add_argument(
        "--combine",
        choices=("yes", "no"),
        default="yes",
        help="when multiple --style are given: 'yes' overlays them on ONE control "
        "image; 'no' renders one image per style and feeds them together as "
        "multi-reference inputs to the model. Ignored for a single style.",
    )
    ap.add_argument(
        "--bg", choices=("black", "white"), default="black", help="control bg color"
    )
    ap.add_argument(
        "--draw-labels",
        action="store_true",
        help="write each instance's class name on the control map",
    )
    ap.add_argument("--max-objs", type=int, default=30)
    ap.add_argument(
        "--resolution",
        default="original",
        help="control-map & generation size: '512'/'json' keeps the 512x512 "
        "annotation size; 'original' restores the original COCO aspect ratio "
        "(long edge 512); 'native' uses the full original COCO pixel size with "
        "no scaling (only rounded to a multiple of 16); any integer N makes an "
        "NxN square (e.g. 1024). The eval-scorable image (--save-gen) is saved "
        "at the model's native output size.",
    )
    ap.add_argument(
        "--orig-ann",
        default=DEFAULT_ORIG_ANN,
        help="original (un-squished) COCO json, read for --resolution original/native",
    )
    ap.add_argument(
        "--lock-output-size",
        action="store_true",
        help="request the resolved --resolution size as the model's OUTPUT size "
        "too. Off by default: only the control map (input side) follows "
        "--resolution and the pipeline picks its own (input-derived) output "
        "size. When set, tags the run dir 'locksize'.",
    )
    ap.add_argument(
        "--no-captions",
        action="store_true",
        help="ignore COCO captions; prompt from the object list only",
    )
    ap.add_argument(
        "--ext-captions",
        default=None,
        help="path to an external per-image caption JSON keyed by COCO file_name "
        "(e.g. {'000000006040.jpg': {'medium': ..., 'fine-grained': ...}}). When "
        "set, the prompt uses this caption instead of the COCO one; pick the "
        "variant with --ext-caption-type. Falls back to the COCO caption for any "
        "image missing from the JSON. Unset by default (uses the COCO caption); the "
        "paper used qwen3.5-9B captions — regenerate your own and pass them here.",
    )
    ap.add_argument(
        "--ext-caption-type",
        default="fine-grained",
        choices=("medium", "fine-grained"),
        help="which caption variant to pull from --ext-captions",
    )
    ap.add_argument(
        "--prompt-template",
        default=str(_HERE / "instance_prompt.txt"),
        help="instruction template; must contain {caption} and {objects} fields",
    )
    ap.add_argument(
        "--no-system-prompt",
        action="store_true",
        help="feed the raw caption+objects directly instead of the template",
    )
    ap.add_argument(
        "--neg-prompt",
        "--negative-prompt",
        dest="neg_prompt",
        default=None,
        help="negative prompt; when set, the run name gets a 'neg' tag",
    )
    ap.add_argument(
        "--run-tag",
        default=None,
        help="free-form string appended to the run directory name, e.g. "
        "--run-tag v2 -> output/<model>/<settings>__v2/",
    )
    ap.add_argument(
        "--save-gen",
        action="store_true",
        help="also save the bare generated image as <file_name> (for eval scoring)",
    )
    ap.add_argument(
        "--offload",
        choices=("auto", "on", "off"),
        default=None,
        help="CPU offload: off=full pipeline on GPU (faster, big card), on=force, "
        "auto=by GPU mem. Default: backend default (auto for qwen).",
    )
    args = ap.parse_args()

    # Resolve the checkpoint: --model wins, else the backend's default so
    # `--backend longcat`/`firered` alone loads the right weights.
    if args.model is None:
        args.model = BACKEND_DEFAULT_MODEL.get(args.backend)
        if args.model is None:
            ap.error(
                f"no default checkpoint for backend {args.backend!r}; "
                f"pass --model explicitly"
            )
        log.info("backend %s -> default model %s", args.backend, args.model)

    # De-duplicate styles, preserving order (mask before box for stable naming).
    order = {"mask": 0, "box": 1}
    styles = sorted(dict.fromkeys(args.style), key=lambda s: order[s])
    combine = args.combine == "yes"
    multi_style = len(styles) > 1

    # Normalize the resolution token ("512" == "json" here, the json is 512x512).
    resolution = "json" if args.resolution == "512" else args.resolution

    # ---- descriptive run directory ------------------------------------------
    # Encodes every knob that changes the output so different settings never
    # share a folder. e.g.  mask+box_separate_res1024_cfg4_step40_seed0_blackbg_neg__v2
    parts = ["+".join(styles)]
    if multi_style:
        parts.append("combined" if combine else "separate")
    parts.append(f"res{args.resolution}")
    if args.lock_output_size:
        parts.append("locksize")
    parts += [f"cfg{args.cfg:g}", f"step{args.steps}", f"seed{args.seed}"]
    parts.append(f"{args.bg}bg")
    if args.draw_labels:
        parts.append("labels")
    if args.no_captions:
        parts.append("nocap")
    elif args.ext_captions:
        # external captions change the prompt -> separate folder per variant so
        # they never overwrite the COCO-caption runs.
        parts.append(f"extcap-{args.ext_caption_type}")
    if args.no_system_prompt:
        parts.append("rawprompt")
    if args.neg_prompt is not None:
        parts.append("neg")
    run_name = "_".join(parts)
    if args.run_tag:
        run_name += f"__{args.run_tag}"

    base_dir = (
        Path(args.output)
        if args.output
        else _TASK_ROOT / "output" / Path(args.model.rstrip("/")).name
    )
    out_dir = base_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = out_dir / "generated"
    if args.save_gen:
        gen_dir.mkdir(parents=True, exist_ok=True)
    log.info("run dir: %s", out_dir)

    if args.n_shards < 1 or not 0 <= args.shard_id < args.n_shards:
        ap.error(f"need n_shards >= 1 and 0 <= shard_id < n_shards (got "
                 f"shard_id={args.shard_id}, n_shards={args.n_shards})")

    ds = instance_data.CocoInstanceData(
        args.ann,
        caption_file=None if args.no_captions else args.captions,
        image_dir=args.image_dir or None,
        orig_ann_file=args.orig_ann if resolution in ("original", "native") else None,
        max_objs=args.max_objs,
    )
    log.info("dataset: %d val images from %s", len(ds), args.ann)

    # Optional external per-image captions (keyed by file_name). Loaded once and
    # reused; an image missing from the JSON falls back to its COCO caption.
    caption_map = None
    if args.ext_captions:
        if args.no_captions:
            ap.error("--ext-captions and --no-captions are mutually exclusive")
        caption_map = load_caption_map(args.ext_captions)
        log.info("using external caption variant: %s", args.ext_caption_type)

    # No --index -> process the whole val set; else expand the index tokens.
    if args.index is None:
        indices = list(range(len(ds)))
    else:
        indices = parse_indices(args.index)
    if not indices:
        ap.error("no valid indices parsed from --index")

    # Round-robin (stride) shard so num_nodes*gpus_per_node processes split the
    # work evenly without overlap: process k handles indices[k::n_shards].
    if args.n_shards > 1:
        sharded = indices[args.shard_id :: args.n_shards]
        log.info(
            "shard %d/%d: %d of %d sample(s)",
            args.shard_id,
            args.n_shards,
            len(sharded),
            len(indices),
        )
        indices = sharded
    if not indices:
        log.info("shard %d/%d has no samples; nothing to do", args.shard_id, args.n_shards)
        return
    log.info("processing %d sample(s)", len(indices))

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

    n_todo = len(indices)
    generated = 0
    skipped = 0
    t_start = time.monotonic()
    for sample in ds.iter_samples(
        indices,
        styles=styles,
        combine=combine,
        draw_labels=args.draw_labels,
        bg=args.bg,
        use_captions=not args.no_captions,
        want_image=bool(args.image_dir),
        resolution=resolution,
    ):
        processed = generated + skipped
        remaining = n_todo - processed
        if args.skip_existing and args.save_gen and (gen_dir / sample["file_name"]).exists():
            skipped += 1
            eta = _remaining_eta(generated, remaining - 1, t_start)
            msg = (
                f"[shard {args.shard_id}] {processed + 1}/{n_todo} skip "
                f"{sample['file_name']} (gen {generated}, skip {skipped})"
            )
            if eta:
                msg += f" remaining ~{eta}"
            log.info(msg)
            continue
        t0 = time.monotonic()
        eta = _remaining_eta(generated, remaining, t_start)
        msg = (
            f"[shard {args.shard_id}] {processed + 1}/{n_todo} "
            f"image_id={sample['image_id']} file={sample['file_name']} "
            f"instances={sample['n_instances']}"
        )
        if eta:
            msg += f" remaining ~{eta}"
        log.info(msg)

        # Pick the caption: external JSON variant if provided (falling back to
        # the COCO caption when the image is absent / the variant is empty),
        # otherwise the COCO caption the dataset already loaded.
        caption = sample["caption"]
        if caption_map is not None:
            entry = caption_map.get(sample["file_name"])
            if entry is None:
                log.warning(
                    "no external caption for %s; falling back to COCO caption",
                    sample["file_name"],
                )
            else:
                ext = (entry.get(args.ext_caption_type) or "").strip()
                if ext:
                    caption = ext
                else:
                    log.warning(
                        "external caption %r empty for %s; falling back",
                        args.ext_caption_type,
                        sample["file_name"],
                    )

        if args.no_system_prompt:
            prompt = f"{caption} Objects present: {sample['objects']}.".strip()
        else:
            prompt = build_prompt(
                caption, sample["objects"], Path(args.prompt_template)
            )
        log.info("prompt: %s", prompt)

        controls = sample["controls"]
        log.info(
            "control input: %d image(s), size %dx%d",
            len(controls),
            controls[0].width,
            controls[0].height,
        )

        # One PIL image -> pass directly; several (separate styles) -> pass the
        # list so the Qwen-Plus pipeline treats them as multi-reference inputs.
        # By default we leave the output size to the pipeline (input-derived):
        # only the control map honors --resolution. --lock-output-size instead
        # requests the resolved size as the model's output size too.
        ow, oh = sample["out_size"]
        size_kw = dict(width=ow, height=oh) if args.lock_output_size else {}
        model_input = controls[0] if len(controls) == 1 else controls
        gen = model.edit(model_input, prompt, **size_kw)
        log.info("generated size (WxH): %dx%d", gen.width, gen.height)

        panels = [*controls, gen]
        if sample["image"] is not None:
            panels.append(sample["image"])
        compare = _triptych(*panels)

        out_path = out_dir / f"{Path(sample['file_name']).stem}_compare.png"
        compare.save(out_path)
        log.info("saved -> %s", out_path)

        if args.save_gen:
            # Save the generated image at its native (as-generated) size.
            g = gen_dir / sample["file_name"]
            gen.save(g)
            log.info("saved generated -> %s (%dx%d)", g, gen.width, gen.height)

        generated += 1
        dt = time.monotonic() - t0
        elapsed = time.monotonic() - t_start
        avg = elapsed / generated
        remaining_after = n_todo - generated - skipped
        eta = _remaining_eta(generated, remaining_after, t_start)
        msg = (
            f"[shard {args.shard_id}] {generated + skipped}/{n_todo} done in {_fmt_dur(dt)} "
            f"(avg {_fmt_dur(avg)}/img, elapsed {_fmt_dur(elapsed)}"
        )
        if eta:
            msg += f", remaining ~{eta}"
        msg += ")"
        log.info(msg)

    if n_todo:
        log.info(
            "[shard %d] finished: generated=%d skipped=%d total=%d elapsed %s",
            args.shard_id,
            generated,
            skipped,
            n_todo,
            _fmt_dur(time.monotonic() - t_start),
        )


if __name__ == "__main__":
    main()
