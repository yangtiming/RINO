"""core — callable HuggingFace image-editing backends.

    from core import build_model, available
    model = build_model("qwen")                 # HF id by default
    model = build_model("qwen", model_path="/local/ckpt", steps=12)
    out = model.edit(image, "convert this image into a depth map")

Add a model by dropping a new ``<name>.py`` in this package that defines a
class decorated with ``@register("<key>")`` and importing it below.
"""

from __future__ import annotations

from .base import USE_DEFAULT, ImageEditModel
from .registry import available, build_model, register

# Import each backend module so its @register decorator runs. Heavy libs
# (diffusers/torch weights) are imported lazily inside each backend's load().
from . import qwen_image_edit  # noqa: F401  -> registers "qwen"
from . import longcat_image_edit  # noqa: F401  -> registers "longcat"
from . import firered_image_edit  # noqa: F401  -> registers "firered"

__all__ = [
    "ImageEditModel",
    "USE_DEFAULT",
    "register",
    "build_model",
    "available",
]
