"""LongCat-Image-Edit backend (Meituan) — secondary, currently untested.

Kept as the reference template for adding a new model: copy this file, rename
the class, set ``@register("...")`` and ``DEFAULT_MODEL``, and adjust the
pipeline class / ``edit`` call signature to match the new model. Nothing else
in the project needs to change — tasks resolve backends purely by key.
"""

from __future__ import annotations

import logging

import torch
from PIL import Image

from .base import USE_DEFAULT, ImageEditModel
from .registry import register

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "meituan-longcat/LongCat-Image-Edit"


@register("longcat")
class LongCatImageEdit(ImageEditModel):
    """LongCat-Image-Edit. Mirrors the Qwen wrapper; not yet validated here."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        steps: int = 50,
        true_cfg_scale: float = 4.5,
        seed: int | None = 0,
        negative_prompt: str = "",
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.steps = steps
        self.true_cfg_scale = true_cfg_scale
        self.seed = seed
        self.negative_prompt = negative_prompt
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import LongCatImageEditPipeline

        logger.info("loading LongCat-Image-Edit from %s", self.model_path)
        pipe = LongCatImageEditPipeline.from_pretrained(
            self.model_path, torch_dtype=self.dtype
        )
        if self.device.startswith("cuda"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)
        pipe.set_progress_bar_config(disable=None)
        self._pipe = pipe

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        *,
        steps: int | None = None,
        true_cfg_scale: float | None = None,
        seed: object = USE_DEFAULT,
    ) -> Image.Image:
        self.load()
        seed_val = self.seed if seed is USE_DEFAULT else seed
        generator = torch.manual_seed(seed_val) if seed_val is not None else None
        out = self._pipe(
            image,
            prompt,
            negative_prompt=self.negative_prompt,
            generator=generator,
            num_inference_steps=self.steps if steps is None else steps,
            guidance_scale=(
                self.true_cfg_scale if true_cfg_scale is None else true_cfg_scale
            ),
            num_images_per_prompt=1,
        )
        return out.images[0]
