"""rmsnorm_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: weight ``3 tokens T + G (T + 5) + 6``, without
    ``2 tokens T + 5 G + 6``, modulate ``4 tokens T + G (T + 6) + 6`` (``G``:
    groups of 128 tokens)."""
    tokens, t, g = p["tokens"], _tiles(p["features"]), _tiles(p["tokens"])
    if p["modulate"]:
        return 4 * tokens * t + g * (t + 6) + 6
    if p["weight"]:
        return 3 * tokens * t + g * (t + 5) + 6
    return 2 * tokens * t + 5 * g + 6
