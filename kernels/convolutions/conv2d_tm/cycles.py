"""conv2d_tm's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES
from ipu_kernels.convolutions.windows import pixel_words


def _tiles(n: int) -> int:
    return -(-n // LANES)


def cycles(p: Mapping[str, Any]) -> int:
    """A word a channel and tap, for each 128 output channels: the start, per
    output row (pass, pixel) its words, per image row the row step and the
    bottom-clip word, per pass the pass step."""
    cin, passes = p["cin"], _tiles(p["cout"])
    tail = cin > LANES and cin % LANES > 0  # bodies 6-11: kw = 1, a part-filled last x tile
    assert not tail or p["kw"] == 1, "conv2d_tm takes a part-filled last x tile with kw 1"
    mode = p["act"] + 3 * bool(p["residual"]) + 6 * tail
    return passes * (pixel_words(p, cin + _tiles(cin), 1 if tail else 2) + 3) + 4 + mode
