"""swiglu_gate's exact cycles (``[kernel] cycles``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """3 words a row (2 of a plain product, no gate), plus setup and HALT."""
    return (3 if p["gate"] else 2) * p["channels"] * _tiles(p["tokens"]) + 2
