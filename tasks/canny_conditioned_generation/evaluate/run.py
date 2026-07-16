#!/usr/bin/env python3
"""RINO zero-shot evaluation for edge / sketch / line generation tasks.

This script follows the ControlNet++ edge-task evaluation layout:

  root/
    annotations/{uid}.png
    real/{uid}.png
    images/group_0/{uid}.png
    images/group_0/{uid}_edge.png      # canny
    images/group_0/{uid}_lineart.png   # hed / lineart

The generation side treats the extracted condition map as an RGB input image for
Qwen-Image-Edit. The evaluation side re-extracts the condition from generated
images and compares it to annotations with the same metrics used by
ControlNet++: Canny uses F1, MS-SSIM, and PSNR; HED/LineArt use MS-SSIM and PSNR.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


HED_MODEL_URL = (
    "https://huggingface.co/lllyasviel/Annotators/resolve/main/"
    "ControlNetHED.pth"
)
LINEART_MODEL_URL = (
    "https://huggingface.co/spaces/awacke1/Image-to-Line-Drawings/resolve/main/"
    "model.pth"
)

DEFAULT_PROMPTS = {
    "canny": (
        "The input image is a Canny edge map with white edges on a black "
        "background. Generate a photorealistic image whose object boundaries "
        "and spatial layout follow the edge map closely. Do not preserve the "
        "black background or white-line drawing style. Caption: {caption}"
    ),
    "hed": (
        "The input image is a soft edge/sketch map. Generate a photorealistic "
        "image whose major contours, object boundaries, and layout follow this "
        "edge map closely. Do not preserve the sketch-map style. Caption: "
        "{caption}"
    ),
    "lineart": (
        "The input image is a line drawing. Generate a photorealistic image "
        "whose shapes, contours, and spatial layout follow the line drawing "
        "closely. Do not preserve the line-art style. Caption: {caption}"
    ),
}

# Caption-only baseline (A1 floor): the SAME editor (Qwen-Image-Edit) is given a
# blank placeholder image and must generate from the caption alone. Holding the
# model fixed and removing only the structural input isolates the contribution
# of the canny condition. The metric reference stays the GT canny of the real
# image, so scoring is unchanged.
CAPTION_ONLY_PROMPT = (
    "The input image is a blank gray placeholder with no content; ignore it. "
    "Generate a photorealistic image based only on the caption. "
    "Caption: {caption}"
)

# VLM-text baseline (text family, rank-10): the canny IMAGE is replaced by a TEXT
# description of it produced offline by a vision-language model (see
# evaluate/scripts/vlm_caption_canny.py). The SAME editor (Qwen-Image-Edit) gets a blank
# placeholder image + the caption + that layout description, so the canny's
# spatial information must survive a language bottleneck. This is the upper bound
# of the text-mediated-structure family. The per-uid description is injected at
# {edge_desc}; the metric reference stays the GT canny of the real image.
VLM_TEXT_PROMPT = (
    "The input image is a blank gray placeholder with no content; ignore it. "
    "Generate a photorealistic image that matches the caption and follows the "
    "described spatial layout as closely as possible. "
    "Caption: {caption}\n"
    "Spatial layout (derived from the scene's edge map): {edge_desc}"
)


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def require_import(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except ImportError as exc:
        die(
            f"Missing dependency '{module_name}'. Install dependencies with "
            f"`pip install -r requirements-rino-edge.txt` or install: "
            f"{install_hint}\nOriginal error: {exc}"
        )


def task_suffix(task: str) -> str:
    return "_edge.png" if task == "canny" else "_lineart.png"


def pil_resample() -> Tuple[Any, Any]:
    from PIL import Image

    if hasattr(Image, "Resampling"):
        return Image.Resampling.BICUBIC, Image.Resampling.NEAREST
    return Image.BICUBIC, Image.NEAREST


def format_prompt(template: str, caption: str, task: str, edge_desc: str = "") -> str:
    return (
        template.replace("{caption}", caption)
        .replace("{task}", task)
        .replace("{edge_desc}", edge_desc)
    )


def load_edge_descriptions(path: str) -> Dict[str, str]:
    """uid -> VLM description of the canny map, from a jsonl cache."""
    descs: Dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        die(f"--edge-desc-file not found: {path}")
    with p.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            descs[str(record["uid"])] = str(record["desc"])
    if not descs:
        die(f"--edge-desc-file is empty: {path}")
    return descs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def dataset_key(dataset_name: str) -> str:
    return Path(dataset_name).name if "/" in dataset_name else dataset_name


def build_run_name(args: argparse.Namespace) -> str:
    if args.run_name:
        return args.run_name
    model_name = args.model_id.split("/")[-1].replace(".", "_")
    return (
        f"{args.task}_{model_name}_cfg{args.true_cfg_scale:g}_"
        f"steps{args.num_inference_steps}_seed{args.seed}"
    )


def run_root(args: argparse.Namespace) -> Path:
    return (
        Path(args.output_dir)
        / dataset_key(args.dataset_name)
        / args.dataset_split
        / build_run_name(args)
    )


def ensure_output_dirs(root: Path, num_groups: int) -> None:
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "real").mkdir(parents=True, exist_ok=True)
    (root / "visualization").mkdir(parents=True, exist_ok=True)
    for group_id in range(num_groups):
        (root / "images" / f"group_{group_id}").mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_jsonl(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")


def valid_image_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def selected_indices(total: int, start_index: int, max_samples: Optional[int]) -> List[int]:
    end = total if max_samples is None else min(total, start_index + max_samples)
    if start_index < 0 or start_index >= total:
        die(f"start-index {start_index} is outside dataset range [0, {total}).")
    return list(range(start_index, end))


def load_eval_dataset(args: argparse.Namespace):
    datasets = require_import("datasets", "datasets")
    if Path(args.dataset_name).exists():
        loaded = datasets.load_from_disk(args.dataset_name)
        if hasattr(loaded, "keys") and args.dataset_split in loaded:
            return loaded[args.dataset_split]
        return loaded
    return datasets.load_dataset(
        args.dataset_name,
        cache_dir=args.cache_dir,
        split=args.dataset_split,
    )


def get_torch_dtype(torch_module: Any, dtype_name: str):
    if dtype_name == "auto":
        return None
    if not hasattr(torch_module, dtype_name):
        die(f"torch dtype '{dtype_name}' does not exist.")
    return getattr(torch_module, dtype_name)


def make_generator(torch_module: Any, device: str, seed: int):
    if device.startswith("cuda"):
        return torch_module.Generator(device=device).manual_seed(seed)
    return torch_module.Generator().manual_seed(seed)


def load_qwen_pipeline(args: argparse.Namespace):
    torch = require_import("torch", "torch torchvision")
    diffusers = require_import(
        "diffusers",
        "git+https://github.com/huggingface/diffusers.git transformers accelerate",
    )

    dtype = get_torch_dtype(torch, args.torch_dtype)
    pipeline_cls = getattr(diffusers, "QwenImageEditPipeline", None)
    if pipeline_cls is None:
        pipeline_cls = getattr(diffusers, "DiffusionPipeline", None)
    if pipeline_cls is None:
        die("diffusers does not expose QwenImageEditPipeline or DiffusionPipeline.")

    kwargs: Dict[str, Any] = {}
    if args.device_map:
        kwargs["device_map"] = args.device_map

    if dtype is not None:
        try:
            kwargs["torch_dtype"] = dtype
            pipe = pipeline_cls.from_pretrained(args.model_id, **kwargs)
        except TypeError:
            kwargs.pop("torch_dtype", None)
            kwargs["dtype"] = dtype
            pipe = pipeline_cls.from_pretrained(args.model_id, **kwargs)
    else:
        pipe = pipeline_cls.from_pretrained(args.model_id, **kwargs)

    if args.cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    elif not args.device_map:
        if dtype is not None and hasattr(pipe, "to"):
            pipe.to(dtype)
        pipe.to(args.device)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=args.disable_progress)
    return pipe


def run_qwen_edit(
    pipe: Any,
    condition_image: Any,
    prompt: str,
    generator: Any,
    args: argparse.Namespace,
):
    call_kwargs: Dict[str, Any] = {
        "image": condition_image,
        "prompt": prompt,
        "generator": generator,
        "true_cfg_scale": args.true_cfg_scale,
        "negative_prompt": args.negative_prompt,
        "num_inference_steps": args.num_inference_steps,
    }
    try:
        return pipe(**call_kwargs).images[0]
    except TypeError as exc:
        message = str(exc)
        if "true_cfg_scale" not in message and "unexpected keyword" not in message:
            raise
        call_kwargs["guidance_scale"] = call_kwargs.pop("true_cfg_scale")
        return pipe(**call_kwargs).images[0]


def load_edge_reward_model(task: str, device: str, model_cache_dir: Path, args: argparse.Namespace):
    if task == "canny":
        return None

    torch = require_import("torch", "torch torchvision")
    import torch.nn as nn

    model_cache_dir.mkdir(parents=True, exist_ok=True)
    if task == "lineart":
        model = LineDrawingModel(nn)
        state_dict = torch.hub.load_state_dict_from_url(
            args.lineart_model_url,
            model_dir=str(model_cache_dir),
            map_location=torch.device("cpu"),
        )
        model.load_state_dict(state_dict)
    elif task == "hed":
        model = HEDDetector(args.hed_model_url, model_cache_dir)
    else:
        die(f"Unsupported task: {task}")
    model.eval()
    model.to(device)
    return model


def LineDrawingModel(nn_module: Any):
    torch = require_import("torch", "torch torchvision")
    norm_layer = nn_module.InstanceNorm2d

    class ResidualBlock(nn_module.Module):
        def __init__(self, in_features: int):
            super().__init__()
            self.conv_block = nn_module.Sequential(
                nn_module.ReflectionPad2d(1),
                nn_module.Conv2d(in_features, in_features, 3),
                norm_layer(in_features),
                nn_module.ReLU(inplace=True),
                nn_module.ReflectionPad2d(1),
                nn_module.Conv2d(in_features, in_features, 3),
                norm_layer(in_features),
            )

        def forward(self, x):
            return x + self.conv_block(x)

    class _LineDrawingModel(nn_module.Module):
        def __init__(self, input_nc: int = 3, output_nc: int = 1):
            super().__init__()
            self.model0 = nn_module.Sequential(
                nn_module.ReflectionPad2d(3),
                nn_module.Conv2d(input_nc, 64, 7),
                norm_layer(64),
                nn_module.ReLU(inplace=True),
            )

            layers: List[Any] = []
            in_features = 64
            out_features = in_features * 2
            for _ in range(2):
                layers += [
                    nn_module.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                    norm_layer(out_features),
                    nn_module.ReLU(inplace=True),
                ]
                in_features = out_features
                out_features = in_features * 2
            self.model1 = nn_module.Sequential(*layers)

            self.model2 = nn_module.Sequential(
                *[ResidualBlock(in_features) for _ in range(3)]
            )

            layers = []
            out_features = in_features // 2
            for _ in range(2):
                layers += [
                    nn_module.ConvTranspose2d(
                        in_features,
                        out_features,
                        3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                    ),
                    norm_layer(out_features),
                    nn_module.ReLU(inplace=True),
                ]
                in_features = out_features
                out_features = in_features // 2
            self.model3 = nn_module.Sequential(*layers)

            self.model4 = nn_module.Sequential(
                nn_module.ReflectionPad2d(3),
                nn_module.Conv2d(64, output_nc, 7),
                nn_module.Sigmoid(),
            )

        def forward(self, x, cond=None):
            del cond
            out = self.model0(x)
            out = self.model1(out)
            out = self.model2(out)
            out = self.model3(out)
            return self.model4(out)

    return _LineDrawingModel()


def HEDDetector(model_url: str, model_cache_dir: Path):
    torch = require_import("torch", "torch torchvision")
    nn = torch.nn

    class _DoubleConvBlock(nn.Module):
        def __init__(self, input_channel: int, output_channel: int, layer_number: int):
            super().__init__()
            convs = []
            convs.append(
                nn.Conv2d(
                    in_channels=input_channel,
                    out_channels=output_channel,
                    kernel_size=(3, 3),
                    stride=(1, 1),
                    padding=1,
                )
            )
            for _ in range(1, layer_number):
                convs.append(
                    nn.Conv2d(
                        in_channels=output_channel,
                        out_channels=output_channel,
                        kernel_size=(3, 3),
                        stride=(1, 1),
                        padding=1,
                    )
                )
            self.convs = nn.Sequential(*convs)
            self.projection = nn.Conv2d(
                in_channels=output_channel,
                out_channels=1,
                kernel_size=(1, 1),
                stride=(1, 1),
                padding=0,
            )

        def forward(self, x, down_sampling: bool = False):
            h = x
            if down_sampling:
                h = torch.nn.functional.max_pool2d(h, kernel_size=(2, 2), stride=(2, 2))
            for conv in self.convs:
                h = conv(h)
                h = torch.nn.functional.relu(h)
            return h, self.projection(h)

    class _ControlNetHED(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.Parameter(torch.zeros(size=(1, 3, 1, 1)))
            self.block1 = _DoubleConvBlock(3, 64, 2)
            self.block2 = _DoubleConvBlock(64, 128, 2)
            self.block3 = _DoubleConvBlock(128, 256, 3)
            self.block4 = _DoubleConvBlock(256, 512, 3)
            self.block5 = _DoubleConvBlock(512, 512, 3)

        def forward(self, x):
            h = x - self.norm
            h, projection1 = self.block1(h)
            h, projection2 = self.block2(h, down_sampling=True)
            h, projection3 = self.block3(h, down_sampling=True)
            h, projection4 = self.block4(h, down_sampling=True)
            _, projection5 = self.block5(h, down_sampling=True)
            return projection1, projection2, projection3, projection4, projection5

    class _HEDDetector(nn.Module):
        def __init__(self):
            super().__init__()
            state_dict = torch.hub.load_state_dict_from_url(
                model_url,
                model_dir=str(model_cache_dir),
                map_location=torch.device("cpu"),
            )
            self.net = _ControlNetHED()
            self.net.load_state_dict(state_dict)

        def forward(self, input_image):
            height, width = input_image.shape[2], input_image.shape[3]
            edges = self.net((input_image * 255).clip(0, 255))
            edges = [
                torch.nn.functional.interpolate(edge, size=(height, width), mode="bilinear")
                for edge in edges
            ]
            edges = torch.stack(edges, dim=1)
            edge = 1 / (1 + torch.exp(-torch.mean(edges, dim=1)))
            edge = (edge * 255.0).clip(0, 255).to(torch.uint8)
            return edge / 255.0

    return _HEDDetector()


def extract_condition(
    image: Any,
    task: str,
    device: str,
    reward_model: Any = None,
    lineart_annotation: bool = False,
    canny_low: float = 0.1,
    canny_high: float = 0.2,
):
    torch = require_import("torch", "torch torchvision")
    require_import("torchvision", "torchvision")
    from torchvision.transforms import functional as tvf

    if task == "canny":
        kornia = require_import("kornia", "kornia")
        tensor = tvf.pil_to_tensor(image).unsqueeze(0).to(device).float() / 255.0
        with torch.no_grad():
            edge = kornia.filters.canny(tensor, canny_low, canny_high)[1]
        return tvf.to_pil_image(edge.squeeze(0).cpu(), "L").convert("RGB")

    if reward_model is None:
        die(f"Task '{task}' needs a loaded reward model.")

    tensor = tvf.pil_to_tensor(image).unsqueeze(0).to(device).float() / 255.0
    with torch.no_grad():
        condition = reward_model(tensor)
    if task == "lineart" and lineart_annotation:
        condition = 1 - condition
    condition = condition.reshape(image.size[1], image.size[0]).detach().cpu()
    return tvf.to_pil_image(condition, "L").convert("RGB")


def generated_outputs_exist(root: Path, uid: str, task: str, num_groups: int) -> bool:
    suffix = task_suffix(task)
    for group_id in range(num_groups):
        group_dir = root / "images" / f"group_{group_id}"
        if not valid_image_file(group_dir / f"{uid}.png"):
            return False
        if not valid_image_file(group_dir / f"{uid}{suffix}"):
            return False
    return (
        valid_image_file(root / "annotations" / f"{uid}.png")
        and valid_image_file(root / "real" / f"{uid}.png")
    )


def write_aur_manifest(root: Path, metadata: Sequence[Dict[str, Any]], task: str, num_groups: int) -> None:
    manifest_path = root / "aur_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["uid", "caption", "condition_path", "group_id", "generated_path"])
        for row in metadata:
            uid = row["uid"]
            for group_id in range(num_groups):
                writer.writerow(
                    [
                        uid,
                        row["caption"],
                        str(root / "annotations" / f"{uid}.png"),
                        group_id,
                        str(root / "images" / f"group_{group_id}" / f"{uid}.png"),
                    ]
                )


def generate(args: argparse.Namespace, root: Path) -> List[Dict[str, Any]]:
    from PIL import Image

    bicubic, nearest = pil_resample()
    seed_everything(args.seed)
    ensure_output_dirs(root, args.num_groups)
    dataset = load_eval_dataset(args)
    indices = selected_indices(len(dataset), args.start_index, args.max_samples)

    save_json(root / "run_config.json", vars(args))
    metadata_path = root / "metadata.jsonl"
    if args.rewrite_metadata and metadata_path.exists():
        metadata_path.unlink()

    import torch

    extractor_device = args.extractor_device or args.device
    edge_model = load_edge_reward_model(
        args.task,
        extractor_device,
        Path(args.model_cache_dir),
        args,
    )
    pipe = load_qwen_pipeline(args)
    if args.prompt_template:
        prompt_template = args.prompt_template
    elif args.baseline == "caption_only":
        prompt_template = CAPTION_ONLY_PROMPT
    elif args.baseline == "vlm_text":
        prompt_template = VLM_TEXT_PROMPT
    else:
        prompt_template = DEFAULT_PROMPTS[args.task]

    # Baselines that replace the canny condition with a fixed blank canvas (the
    # structural signal is removed from the image channel). caption_only keeps
    # only the caption; vlm_text additionally supplies a text description of the
    # canny in the prompt.
    blank_baselines = {"caption_only", "vlm_text"}
    blank_input = (
        Image.new("RGB", (args.resolution, args.resolution), (128, 128, 128))
        if args.baseline in blank_baselines else None
    )
    edge_descs: Dict[str, str] = {}
    if args.baseline == "vlm_text":
        if not args.edge_desc_file:
            die("--baseline vlm_text requires --edge-desc-file")
        edge_descs = load_edge_descriptions(args.edge_desc_file)

    metadata: List[Dict[str, Any]] = []
    start_time = time.time()
    for sample_no, idx in enumerate(indices, start=1):
        uid = str(idx)
        if args.skip_existing and generated_outputs_exist(root, uid, args.task, args.num_groups):
            caption = str(dataset[idx][args.prompt_column])
            metadata.append({"uid": uid, "index": idx, "caption": caption, "skipped": True})
            print(f"[{sample_no}/{len(indices)}] skip existing uid={uid}")
            continue

        item = dataset[idx]
        if args.image_column not in item:
            die(f"Dataset item has no image column '{args.image_column}'.")
        if args.prompt_column not in item:
            die(f"Dataset item has no prompt column '{args.prompt_column}'.")

        original = item[args.image_column].convert("RGB").resize(
            (args.resolution, args.resolution), bicubic
        )
        caption = str(item[args.prompt_column])
        condition = extract_condition(
            original,
            args.task,
            extractor_device,
            reward_model=edge_model,
            lineart_annotation=True,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
        ).resize((args.resolution, args.resolution), nearest)
        condition.save(root / "annotations" / f"{uid}.png")
        original.save(root / "real" / f"{uid}.png")

        edge_desc = ""
        if args.baseline == "vlm_text":
            edge_desc = edge_descs.get(uid, "")
            if not edge_desc:
                die(f"vlm_text: no edge description for uid={uid} in {args.edge_desc_file}")
        prompt = format_prompt(prompt_template, caption, args.task, edge_desc)
        print(f"[{sample_no}/{len(indices)}] generate uid={uid}: {caption[:100]}")
        for group_id in range(args.num_groups):
            group_dir = root / "images" / f"group_{group_id}"
            image_path = group_dir / f"{uid}.png"
            pred_condition_path = group_dir / f"{uid}{task_suffix(args.task)}"
            group_seed = args.seed + idx * args.num_groups + group_id

            if (
                args.skip_existing
                and valid_image_file(image_path)
                and valid_image_file(pred_condition_path)
            ):
                continue

            generator = make_generator(torch, args.device, group_seed)
            model_input = blank_input if args.baseline in blank_baselines else condition
            output = run_qwen_edit(pipe, model_input, prompt, generator, args)
            output = output.convert("RGB").resize((args.resolution, args.resolution), bicubic)
            output.save(image_path)

            pred_condition = extract_condition(
                output,
                args.task,
                extractor_device,
                reward_model=edge_model,
                lineart_annotation=False,
                canny_low=args.canny_low,
                canny_high=args.canny_high,
            ).resize((args.resolution, args.resolution), nearest)
            pred_condition.save(pred_condition_path)

        record = {
            "uid": uid,
            "index": idx,
            "caption": caption,
            "prompt": prompt,
            "condition_path": str(root / "annotations" / f"{uid}.png"),
            "real_path": str(root / "real" / f"{uid}.png"),
        }
        metadata.append(record)
        append_jsonl(metadata_path, record)

    write_aur_manifest(root, metadata, args.task, args.num_groups)
    elapsed = time.time() - start_time
    print(f"Generation complete: {len(indices)} samples in {elapsed:.1f}s")
    return metadata


def list_annotation_files(root: Path, max_samples: Optional[int] = None) -> List[Path]:
    files = sorted((root / "annotations").glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    if max_samples is not None:
        return files[:max_samples]
    return files


def read_grayscale_tensor(path: Path, device: str):
    require_import("numpy", "numpy")
    torch = require_import("torch", "torch")
    from PIL import Image
    import numpy as np

    array = np.array(Image.open(path).convert("L"))
    return torch.from_numpy(array).to(device)


def compute_edge_metrics(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
    torch = require_import("torch", "torch")
    require_import("torchmetrics", "torchmetrics")
    from einops import rearrange
    from torchmetrics.classification import BinaryF1Score
    from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
    from torchmetrics.image import PeakSignalNoiseRatio

    device = args.metric_device or ("cuda" if torch.cuda.is_available() else "cpu")
    ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    f1 = BinaryF1Score().to(device)

    annotation_files = list_annotation_files(root, args.metric_max_samples)
    if not annotation_files:
        die(f"No annotations found in {root / 'annotations'}")

    sums: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    suffix = task_suffix(args.task)

    for anno_path in annotation_files:
        uid = anno_path.stem
        gt_condition = read_grayscale_tensor(anno_path, device)
        gt_condition = rearrange(gt_condition, "h w -> 1 1 h w").repeat(
            args.num_groups, 1, 1, 1
        )

        pred_paths = [
            root / "images" / f"group_{group_id}" / f"{uid}{suffix}"
            for group_id in range(args.num_groups)
        ]
        missing = [str(path) for path in pred_paths if not path.exists()]
        if missing:
            die(f"Missing extracted condition files for uid={uid}: {missing[:3]}")

        pred_condition = [read_grayscale_tensor(path, device) for path in pred_paths]
        pred_condition = torch.stack(pred_condition)
        pred_condition = rearrange(pred_condition, "b h w -> b 1 h w")

        if args.task == "lineart":
            if args.lineart_invert_mode == "official":
                pred_condition = 1 - pred_condition
            else:
                pred_condition = 255 - pred_condition

        ssim_score = ssim(
            (pred_condition / 255.0).clip(0, 1),
            (gt_condition / 255.0).clip(0, 1),
        )
        psnr_score = psnr(
            (pred_condition / 255.0).clip(0, 1),
            (gt_condition / 255.0).clip(0, 1),
        )
        if torch.isinf(psnr_score):
            psnr_score = torch.tensor(100.0, device=device)

        sample_result = {
            "ssim": float(ssim_score.item()),
            "psnr": float(psnr_score.item()),
        }

        if args.task == "canny":
            gt_binary = gt_condition.clone()
            pred_binary = pred_condition.clone()
            gt_binary[gt_binary == 255] = 1
            pred_binary[pred_binary == 255] = 1
            f1_score = f1(pred_binary.flatten(), gt_binary.flatten())
            sample_result["f1"] = float(f1_score.item())

        for key, value in sample_result.items():
            sums[key] += value
            counts[key] += 1

    metrics: Dict[str, Any] = {key: sums[key] / counts[key] for key in sums}
    metrics["Number of Samples"] = len(annotation_files)
    metrics["Number of Groups"] = args.num_groups
    metrics["task"] = args.task
    save_json(root / "edge_results.json", metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"Edge metrics saved to: {root / 'edge_results.json'}")
    return metrics


def load_metadata_captions(root: Path) -> Dict[str, str]:
    captions: Dict[str, str] = {}
    metadata_path = root / "metadata.jsonl"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                captions[str(record["uid"])] = str(record["caption"])
    return captions


def compute_clip_score(args: argparse.Namespace, root: Path, dataset: Optional[Any] = None) -> Dict[str, Any]:
    torch = require_import("torch", "torch")
    require_import("torchmetrics", "torchmetrics")
    from PIL import Image
    from torchmetrics.multimodal.clip_score import CLIPScore
    from torchvision.transforms.functional import pil_to_tensor

    device = args.metric_device or ("cuda" if torch.cuda.is_available() else "cpu")
    metric = CLIPScore(model_name_or_path=args.clip_model).to(device)
    captions = load_metadata_captions(root)
    if not captions:
        if dataset is None:
            dataset = load_eval_dataset(args)
        for anno_path in list_annotation_files(root, args.metric_max_samples):
            uid = anno_path.stem
            captions[uid] = str(dataset[int(uid)][args.prompt_column])

    annotation_files = list_annotation_files(root, args.metric_max_samples)
    for anno_path in annotation_files:
        uid = anno_path.stem
        prompt = captions[uid]
        images = []
        for group_id in range(args.num_groups):
            image_path = root / "images" / f"group_{group_id}" / f"{uid}.png"
            images.append(pil_to_tensor(Image.open(image_path).convert("RGB")).to(device))
        metric.update(torch.stack(images), [prompt] * args.num_groups)

    score = metric.compute()
    metrics = {
        "clip_score": float(score.item()),
        "Number of Samples": len(annotation_files),
        "Number of Groups": args.num_groups,
        "clip_model": args.clip_model,
    }
    save_json(root / "clip_results.json", metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"CLIP results saved to: {root / 'clip_results.json'}")
    return metrics


def compute_fid(args: argparse.Namespace, root: Path) -> Dict[str, Any]:
    cleanfid = require_import("cleanfid", "clean-fid")
    fid = cleanfid.fid

    scores = []
    for group_id in range(args.num_groups):
        group_dir = root / "images" / f"group_{group_id}"
        score = fid.compute_fid(
            str(root / "real"),
            str(group_dir),
            dataset_res=args.resolution,
            batch_size=args.fid_batch_size,
        )
        scores.append(float(score))

    metrics = {
        "fid": sum(scores) / len(scores),
        "fid_by_group": scores,
        "Number of Groups": args.num_groups,
    }
    save_json(root / "fid_results.json", metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"FID results saved to: {root / 'fid_results.json'}")
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RINO zero-shot edge/sketch/line generation evaluation."
    )
    parser.add_argument("--task", choices=["canny", "hed", "lineart"], default="canny")
    parser.add_argument(
        "--mode",
        choices=["all", "generate", "metrics"],
        default="all",
        help="'all' generates then computes edge fidelity; FID/CLIP require flags.",
    )
    parser.add_argument("--dataset-name", default="limingcv/MultiGen-20M_canny_eval")
    parser.add_argument("--dataset-split", default="validation")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--prompt-column", default="text")
    parser.add_argument("--cache-dir", default="data/huggingface_datasets")
    parser.add_argument("--output-dir", default="work_dirs/rino_eval_dirs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--model-id", default="Qwen/Qwen-Image-Edit")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num-groups", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--negative-prompt", default=" ")
    parser.add_argument("--prompt-template", default=None)
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional diffusers device_map, e.g. cuda, balanced. If set, skip pipe.to(device).",
    )
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument("--extractor-device", default=None)
    parser.add_argument("--metric-device", default=None)
    parser.add_argument("--metric-max-samples", type=int, default=None)
    parser.add_argument("--model-cache-dir", default="data/model_cache")
    parser.add_argument("--hed-model-url", default=HED_MODEL_URL)
    parser.add_argument("--lineart-model-url", default=LINEART_MODEL_URL)
    parser.add_argument("--canny-low", type=float, default=0.1)
    parser.add_argument("--canny-high", type=float, default=0.2)
    parser.add_argument(
        "--baseline", choices=["none", "caption_only", "vlm_text"], default="none",
        help="caption_only (A1 floor): keep the model (Qwen-Image-Edit) but feed a "
             "blank placeholder image + a caption-only prompt. vlm_text: blank image "
             "+ caption + a per-uid VLM text description of the canny (needs "
             "--edge-desc-file). The metric reference stays the GT canny of the real "
             "image for all baselines.",
    )
    parser.add_argument(
        "--edge-desc-file", default=None,
        help="jsonl cache of {uid, desc} VLM canny descriptions; required for "
             "--baseline vlm_text (see evaluate/scripts/vlm_caption_canny.py).",
    )
    parser.add_argument(
        "--lineart-invert-mode",
        choices=["official", "corrected"],
        default="official",
        help=(
            "ControlNet++ eval_edge.py uses `1 - pred_condition` for lineart. "
            "Use 'official' for script-level comparability, 'corrected' for 255-based inversion."
        ),
    )
    parser.add_argument("--compute-clip", action="store_true")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--compute-fid", action="store_true")
    parser.add_argument("--fid-batch-size", type=int, default=128)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--rewrite-metadata", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    root = run_root(args)
    print(f"Output root: {root}")

    if args.mode in ("all", "generate"):
        generate(args, root)

    if args.mode in ("all", "metrics"):
        compute_edge_metrics(args, root)
        dataset = None
        if args.compute_clip:
            dataset = load_eval_dataset(args)
            compute_clip_score(args, root, dataset=dataset)
        if args.compute_fid:
            compute_fid(args, root)


if __name__ == "__main__":
    main()
