"""Depth-conditioned zero-shot generation runner."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from controllable_generation.evaluate.run import main  # noqa: E402


if __name__ == "__main__":
    main(default_task="depth", default_output=Path(__file__).resolve().parents[1] / "output")
