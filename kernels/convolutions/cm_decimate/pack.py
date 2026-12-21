"""cm_decimate's packs, loaded by path: x is dwconv2d_cm's ``cm_plane``
(loaded from its folder), y the same plane at (ho, wo, pad_out)
(``cm_plane_out``), and the R_MASK rows ``m`` (``row_masks``).

``m`` row io (one an output row): slot 0 the lanes [s, s + wo) of the y block
the row starts in (s = its first pixel's element % 128), slot 1 the lanes it
spills into the next block, slot 2 every lane (pass 1), slot 3 none.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128

_spec = importlib.util.spec_from_file_location(
    "dwconv2d_cm_pack", Path(__file__).parent.parent / "dwconv2d_cm" / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)

geometry = _PACK.geometry
pixel_index = _PACK.pixel_index
cm_plane = _PACK.cm_plane

Array = Any


def out_params(p: Any) -> dict[str, int]:
    """y's plane: (h, w, pad) = (ceil(h / 2), ceil(w / 2), pad_out)."""
    return {"h": (int(p["h"]) + 1) // 2, "w": (int(p["w"]) + 1) // 2, "pad": int(p["pad_out"])}


class _Plan:
    def __init__(self, params: dict[str, int]) -> None:
        self.params = params


class CmPlaneOut:
    """``[c, ho, wo]`` as dwconv2d_cm's cm plane at pad_out."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return cm_plane.rows(shape, _Plan(out_params(plan.params)))

    def to_rows(self, a: Array, plan: Any) -> Array:
        return cm_plane.to_rows(a, _Plan(out_params(plan.params)))

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        return cm_plane.from_rows(r, _Plan(out_params(plan.params)), shape)


def _slot(lanes: Any) -> bytes:
    bits = 0
    for lane in lanes:
        bits |= 1 << int(lane)
    return bits.to_bytes(LANES // 8, "little")


def row_masks(plan: Any) -> bytes:
    """ho FP32-sized rows, R_MASK slots 0..3 in the first 64 bytes."""
    o = out_params(plan.params)
    pito = o["w"] + o["pad"]
    rows = np.zeros((o["h"], 4 * LANES), dtype=np.uint8)
    for io in range(o["h"]):
        s = ((io + o["pad"]) * pito + o["pad"]) % LANES
        slots = (
            range(s, min(LANES, s + o["w"])),
            range(0, max(0, s + o["w"] - LANES)),
            range(LANES),
            range(0),
        )
        rows[io, : 4 * LANES // 8] = np.frombuffer(
            b"".join(_slot(x) for x in slots), dtype=np.uint8
        )
    return rows.tobytes()


cm_plane_out = CmPlaneOut()
