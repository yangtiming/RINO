"""Backend interface — the single contract every model file implements.

A backend wraps exactly one HuggingFace image-editing pipeline and exposes
one operation:

    edit(image, prompt) -> image

Every vision task in this project (depth, normals, segmentation, ...) is built
purely on top of that call: the task turns its input into an ``(image, prompt)``
request, asks the backend to generate an RGB image, and decodes the result.
Backends therefore know nothing about any task, and tasks know nothing about
any specific model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

#: Sentinel so callers can pass ``seed=None`` (meaning "no seeding") and still
#: distinguish it from "use the backend's configured default".
USE_DEFAULT = object()


class ImageEditModel(ABC):
    """Abstract image-editing backend.

    Subclasses live one-per-file under ``core/`` and register themselves with
    :func:`core.registry.register`. They should keep construction cheap and do
    all heavy weight loading lazily inside :meth:`load` (called automatically on
    the first :meth:`edit`).
    """

    #: Registry key, set by the ``@register("...")`` decorator.
    key: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Instantiate the underlying pipeline. Idempotent; called once."""

    @abstractmethod
    def edit(
        self,
        image: Image.Image,
        prompt: str,
        *,
        steps: int | None = None,
        true_cfg_scale: float | None = None,
        seed: object = USE_DEFAULT,
    ) -> Image.Image:
        """Generate one image from ``(image, prompt)``.

        ``steps`` / ``true_cfg_scale`` override the backend defaults for this
        call only; ``seed`` likewise (pass ``None`` for an unseeded sample).
        """

    # Convenience: ``model(image, prompt)`` == ``model.edit(image, prompt)``.
    def __call__(self, image: Image.Image, prompt: str, **kw) -> Image.Image:
        return self.edit(image, prompt, **kw)
