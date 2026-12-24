"""layernorm_rows's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """The header's count: 7T + 3 a sample; setup, the first sample's
    prologue and the last sample's Y add T + 8 (the last sample's stub is one
    word shorter with one tile)."""
    batch = p["batch"]
    features = p["features"]
    t = _tiles(features)
    return batch * (7 * t + 3) + t + 8 - (t == 1)
