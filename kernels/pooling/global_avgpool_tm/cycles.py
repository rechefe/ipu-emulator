"""global_avgpool_tm's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """3 setup words, one word a row (tile-outer), HALT."""
    return 4 + _tiles(p["channels"]) * p["pixels"]
