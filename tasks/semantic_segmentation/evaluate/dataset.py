"""Switch palette + data loader between supported segmentation datasets."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType


_DATASET = "cityscapes"
_MODULE_MAP = {
    "cityscapes": ("palette", "data"),
    "voc": ("palette_voc", "data_voc"),
    "ade20k": ("palette_ade20k", "data_ade20k"),
}


def current() -> str:
    return _DATASET


def configure(name: str) -> None:
    """Rebind palette/data modules and reload dependents that cache class counts."""
    global _DATASET
    name = name.lower()
    if name not in _MODULE_MAP:
        raise ValueError(f"unsupported dataset: {name}")
    if name == _DATASET and "palette" in sys.modules:
        return
    _DATASET = name

    palette_name, data_name = _MODULE_MAP[name]
    palette_mod = importlib.import_module(palette_name)
    data_mod = importlib.import_module(data_name)
    _install("palette", palette_mod)
    _install("data", data_mod)

    importlib.reload(data_mod)

    for mod_name in ("codec", "codec7", "codec_ade10", "metrics", "refine", "hierarchical"):
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])


def _install(name: str, module: ModuleType) -> None:
    sys.modules[name] = module
    evaluate_pkg = sys.modules.get("evaluate")
    if evaluate_pkg is not None:
        setattr(evaluate_pkg, name, module)
