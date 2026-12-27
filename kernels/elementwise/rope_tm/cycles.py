"""rope_tm's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """3 words a row + 4 on the shift path; 2 a row + 5 with head_dim 256."""
    rows = _tiles(p["features"]) * p["tokens"]
    return 2 * rows + 5 if p["head_dim"] == 256 else 3 * rows + 4
