"""conv2d_cm_s1's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """Setup 4 (+1 to reach the act 1 body); a wrap (next output channel) 3,
    the last one 1 then HALT; an output row 9 cin taps + 2 nch + 4."""
    cin, cout, h, w = (int(p[n]) for n in ("cin", "cout", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nch = -(-cin // 28)
    return 4 + int(p["act"]) + 3 * cout + 2 + cout * nb * (9 * cin + 2 * nch + 4)
