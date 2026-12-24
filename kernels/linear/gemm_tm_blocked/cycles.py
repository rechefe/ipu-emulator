"""gemm_tm_blocked's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES

#: Input tiles a block, and the rows a token block's x and y span at most.
TILES, SPAN = 16, 2048


def _tiles(n: int) -> int:
    return -(-n // LANES)


def blocks(p: Mapping[str, Any]) -> list[int]:
    """The tokens of each token block."""
    rows, wide = (
        p.get("batch", 1) * p["tokens"],
        max(_tiles(p["in_features"]), _tiles(p["out_features"])),
    )
    size = min(rows, p.get("block_tokens") or SPAN // wide)
    return [min(size, rows - first) for first in range(0, rows, size)]


def _agg(p: Mapping[str, Any]) -> bool:
    """The derived agg: the last output tile by AGG where that is cheaper."""
    inp, out = p["in_features"], p["out_features"]
    r = out - LANES * (_tiles(out) - 1)
    return r > 1 and inp + 1 - _tiles(inp) * r > 0


def stretches(p: Mapping[str, Any]) -> list[list[tuple[int, int]]]:
    """Per output tile, its input blocks as ``(MAC words a token, x tiles)``."""
    inp, out = p["in_features"], p["out_features"]
    ct_in, ct_out = _tiles(inp), _tiles(out)
    r = out - LANES * (ct_out - 1)
    agg = _agg(p)
    tiles = [min(TILES, ct_in - first) for first in range(0, ct_in, TILES)]
    ve = [
        (min(inp, LANES * (i * TILES + cb)) - LANES * i * TILES, cb) for i, cb in enumerate(tiles)
    ]
    return [ve] * (ct_out - agg) + [[(cb * r, cb) for cb in tiles]] * agg


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count."""
    seeded = int(p["has_residual"])
    walk = stretches(p)
    agg = _agg(p)
    per_token = sum(
        words + cb + (seeded if i == 0 else 1)
        for tile in walk
        for i, (words, cb) in enumerate(tile)
    )
    n_ib = len(walk[0])
    tiles = 4 * len(walk) + 2 * (n_ib - 1) * len(walk) + (n_ib > 1) * (len(walk) - 2 * agg)
    sizes = blocks(p)
    return per_token * sum(sizes) + (tiles + 2 + (not agg)) * len(sizes) + 6
