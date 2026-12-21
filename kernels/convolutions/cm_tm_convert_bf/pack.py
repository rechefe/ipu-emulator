"""cm_tm_convert_bf's packs, loaded by path: the cm plane (cm_tm_convert's
``cm_plane``, loaded from its folder) and the R_MASK rows ``bm``.

``bm`` row 0: slot 0 every lane; row 1: slot 0 the lanes < n of the last
tile; row 2 + i (swap stage i): slot 0 the lanes with bit i clear, slot 1 the
lanes with bit i set. Slot 7 of every row is every lane (the pass-through
multiplies), the unused slots every lane too.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128

_spec = importlib.util.spec_from_file_location(
    "cm_tm_convert_pack", Path(__file__).parent.parent / "cm_tm_convert" / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)

geometry = _PACK.geometry
pixel_index = _PACK.pixel_index
cm_plane = _PACK.cm_plane


def _slot(lanes: Any) -> bytes:
    bits = 0
    for lane in lanes:
        bits |= 1 << int(lane)
    return bits.to_bytes(LANES // 8, "little")


def stage_masks(plan: Any) -> bytes:
    """The ``bm`` table: 9 rows of R_MASK images."""
    c = int(plan.params["channels"])
    nl = c - LANES * (-(-c // LANES) - 1)
    lanes = np.arange(LANES)
    every = _slot(lanes)
    rows = [every * 8, _slot(lanes[:nl]) + every * 7]
    for i in range(7):
        bit = (lanes >> i) & 1
        rows.append(_slot(lanes[bit == 0]) + _slot(lanes[bit == 1]) + every * 6)
    return b"".join(r.ljust(512, bytes(1)) for r in rows)  # FP32 rows
