"""affine_act_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """Setup and HALT; a group's first and last word; ``s`` a tile, 2 words a row
    (1 without the shift)."""
    words = 2 if p["shift"] else 1
    return 2 + p["batch"] * (2 + _tiles(p["features"]) * (1 + words * p["tokens"]))
