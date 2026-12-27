"""splice_lanes' exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """In a token, each window of a row a word after its last row is loaded,
    one a word; 5 words around the tokens."""
    start, take, c_b = p["start"], p["take"], p["c_b"]
    loads = (start + take - 1) // LANES - start // LANES + 1
    needs = [min(j + (start % LANES > 0), loads - 1) for j in range(_tiles(take))]
    if c_b:
        of_b = _tiles(take + c_b) - take // LANES
        needs += [loads + min(k, _tiles(c_b) - 1) for k in range(of_b)]
    word = -1
    for need in needs:
        word = max(word, need) + 1
    return 5 + p["rows"] * (word + 1)
