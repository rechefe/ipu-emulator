"""channel_scale_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """Setup 2 + HALT, G one word a tile, E one word a tile and one a row."""
    return 3 + _tiles(p["features"]) * (p["rows"] + 2)
