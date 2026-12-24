"""rope's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """rope.asm's count: 4 words a head a step j (every one a MULT), J =
    head_dim / 2 * tiles steps, 4 prologue words and HALT."""
    return 4 * p["heads"] * (p["head_dim"] // 2 * _tiles(p["tokens"])) + 5
