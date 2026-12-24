"""conv_transpose1d_tm_blocked's exact cycles (``[kernel] cycles``): the program's loops, counted."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """Init 2; per parity one word and per output tile 3 around the bias fill
    (t_in + 1 words) and the copy (t_in), a word a tap, one after the clipped
    tap, and its 2 t_in - 1 steps, cin + ct_in + 1 words each."""
    cin, t_in = p["cin"], p["t_in"]
    steps = (2 * t_in - 1) * (cin + -(-cin // LANES) + 1)
    return 2 + 2 * (-(-p["cout"] // LANES) * (3 + 2 * t_in + 1 + 2 + 1 + steps) + 1)
