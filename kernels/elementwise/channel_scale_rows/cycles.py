"""channel_scale_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """Setup 2, the block's end and HALT, G one word a tile, E one word a tile of
    a block (2048 rows; one tile: all) and one a row; 2 more a block past the
    first and 1 for the last's size."""
    tiles, rows = _tiles(p["features"]), p["rows"]
    blocks = 1 if tiles == 1 else -(-rows // max(1, 2048 // tiles))
    return 4 + tiles * (rows + 1 + blocks) + 2 * (blocks - 1) + (blocks > 1)
