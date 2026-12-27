"""maxpool_points's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """The header's cycle count."""
    channels = p["channels"]
    frames = p["frames"]
    points = p["points"]
    ftiles = -(-points // LANES)
    blocks = -(-channels // LANES)
    return 3 + frames * (4 + 2 * blocks + channels * max(3, ftiles))
