"""gated_residual_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """Per tile two words a token and one a block (2048 rows; one tile: all); 4
    words around them, 3 more a block past the first and 1 for the last's size."""
    tiles, tokens = _tiles(p["features"]), p["tokens"]
    blocks = 1 if tiles == 1 else _blocks(tokens, tiles)
    return tiles * (2 * tokens + blocks) + 4 + 3 * (blocks - 1) + (blocks > 1)


def _blocks(rows: int, tiles: int) -> int:
    return -(-rows // max(1, 2048 // tiles))
