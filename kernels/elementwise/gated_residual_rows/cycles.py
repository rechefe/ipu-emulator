"""gated_residual_rows's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """Per tile two words a token and one; 3 words around them."""
    return _tiles(p["features"]) * (2 * p["tokens"] + 1) + 3
