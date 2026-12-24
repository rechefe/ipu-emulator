"""conv2d_tm_agg's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES
from ipu_kernels.convolutions.windows import pixel_words


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """A word an output channel and tap, for each 128 input channels: per pixel
    its words, per output row the row step, the start, the dispatch (mode + 1)
    and HALT."""
    mode = p["act"] + 3 * bool(p["residual"]) + 6 * p["y_p64"]
    return pixel_words(p, _tiles(p["cin"]) * (p["cout"] + 1), 2) + 5 + mode
