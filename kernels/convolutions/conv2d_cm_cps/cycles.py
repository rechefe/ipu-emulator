"""conv2d_cm_cps's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ipu_isa.geometry import LANES


def cycles(p: Mapping[str, Any]) -> int:
    """Setup 4 (+1 to reach the act 1 body), a wrap 3 an (phase, output
    channel), the phase switch 1, the last wrap's test and HALT 2; a row
    9 cin taps + 2 nch + 4."""
    cin, cout, h, w = (int(p[n]) for n in ("cin", "cout", "h", "w"))
    nb = -(-((h + 2) * (w + 1) + 1) // LANES)
    nch = -(-cin // 28)
    return 8 + int(p["act"]) + 6 * cout + 2 * cout * nb * (9 * cin + 2 * nch + 4)
