"""Depth-conditioned generation scorer."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from controllable_generation.evaluate.score import main  # noqa: E402


if __name__ == "__main__":
    main()
