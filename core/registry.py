"""Tiny name -> backend-class registry.

Usage:
    from core import build_model
    model = build_model("qwen", model_path="/path/or/hf-id", steps=12)
    img = model.edit(input_image, "convert this into a depth map")
"""

from __future__ import annotations

from typing import Type

from .base import ImageEditModel

_REGISTRY: dict[str, Type[ImageEditModel]] = {}


def register(key: str):
    """Class decorator: register a backend under ``key``."""

    def _decorate(cls: Type[ImageEditModel]) -> Type[ImageEditModel]:
        if key in _REGISTRY:
            raise ValueError(f"backend {key!r} already registered")
        cls.key = key
        _REGISTRY[key] = cls
        return cls

    return _decorate


def available() -> list[str]:
    """Sorted list of registered backend keys."""
    return sorted(_REGISTRY)


def build_model(key: str, **kwargs) -> ImageEditModel:
    """Construct a backend by key. Extra kwargs go to the backend constructor."""
    try:
        cls = _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"unknown backend {key!r}; available: {available()}"
        ) from None
    return cls(**kwargs)
