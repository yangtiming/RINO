"""Qwen-Image-Edit-2511 backend.

The primary model for the project. One file = one model, so adding another
backend means copying this file's shape, not editing it.
"""

from __future__ import annotations

import logging

import torch
from PIL import Image

from .base import USE_DEFAULT, ImageEditModel
from .registry import register

logger = logging.getLogger(__name__)

#: HuggingFace id — works out of the box (`build_model("qwen")`). Pass a local
#: directory as ``model_path`` to load a pre-downloaded checkpoint instead.
DEFAULT_MODEL = "Qwen/Qwen-Image-Edit-2511"


@register("qwen")
class QwenImageEdit(ImageEditModel):
    """Qwen-Image-Edit-2511 wrapped behind the :class:`ImageEditModel` contract.

    Memory note: the full pipeline is ~58 GB and OOMs a single 48 GB GPU when
    moved with ``.to("cuda")``. ``enable_model_cpu_offload`` keeps only the
    active submodule resident (peak ~42 GB), at the cost of speed.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        steps: int = 40,
        true_cfg_scale: float = 4.0,
        guidance_scale: float = 1.0,
        seed: int | None = 0,
        negative_prompt: str = (
            "photo, photorealistic, road paint, lane marking, white line, yellow line, "
            "crosswalk, text, license plate, shadow, reflection, gradient, texture, "
            "fine detail, brick texture, window frame"
        ),
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.steps = steps
        self.true_cfg_scale = true_cfg_scale
        self.guidance_scale = guidance_scale
        self.seed = seed
        self.negative_prompt = negative_prompt
        self._pipe = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        from diffusers import QwenImageEditPlusPipeline

        logger.info("loading Qwen-Image-Edit from %s", self.model_path)
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            self.model_path, torch_dtype=self.dtype
        )
        if self.device.startswith("cuda"):
            pipe.enable_model_cpu_offload()  # fits a 48 GB GPU; .to(cuda) OOMs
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
            image=image,
            prompt=prompt,
            negative_prompt=self.negative_prompt,
            generator=generator,
            num_inference_steps=self.steps if steps is None else steps,
            true_cfg_scale=(
                self.true_cfg_scale if true_cfg_scale is None else true_cfg_scale
            ),
            guidance_scale=self.guidance_scale,
            num_images_per_prompt=1,
        )
        return out.images[0]
