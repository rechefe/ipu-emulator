"""conv2d_cm_s2's exact cycles (``[kernel] cycles``), by its header's count."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ipu_isa.geometry import LANES

_SPEC = importlib.util.spec_from_file_location(
    "conv2d_cm_s2_cycles_pack", Path(__file__).with_name("pack.py")
)
PACK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(PACK)


def cycles(p: Mapping[str, Any]) -> int:
    """Setup 6, dispatch mode + 1 (+1 qa 2); per output row a prologue (5 at
    qa 0, else 6), 9 (10 at qa 2) a channel, 3 to store, 5 a weight chunk past
    the first; one wrap word an output channel; the last 2 prologue words and
    HALT."""
    cin, cout, ho, wo = (int(p[n]) for n in ("cin", "cout", "ho", "wo"))
    qa = -(-(wo + 2) // LANES) - 1
    nch = -(-cin // 28)
    rows = cout * PACK.nbq(p)
    per_row = (5 if qa == 0 else 6) + (10 if qa == 2 else 9) * cin + 3 + 5 * (nch - 1)
    return 6 + qa + 3 * int(p["act"]) + 1 + (qa == 2) + rows * per_row + cout + 3
