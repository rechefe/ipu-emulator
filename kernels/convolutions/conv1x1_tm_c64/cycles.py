"""conv1x1_tm_c64's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """Two output pixels at once, a word an output channel for each: the start
    and dispatch, per pair ``2 r ct + 1``, per output row the row-end word, the
    final S1 and HALT."""
    h_out, w_out = (p["h_in"] - 1) // p["sh"] + 1, (p["w_in"] - 1) // p["sw"] + 1
    pairs = h_out * ((w_out + 1) // 2)
    return 8 + p["act"] + pairs * (2 * max(p["cout"], 3) * _tiles(p["cin"]) + 1) + h_out
