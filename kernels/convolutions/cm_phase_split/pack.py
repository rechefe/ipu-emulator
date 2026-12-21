"""cm_phase_split's packs, loaded by path: x is dwconv2d_cm's ``cm_plane``
(pad 1), y is conv2d_cm_s2's ``phase_split`` rows, and ``m`` the R_MASK rows.

``m`` row B (one a y block): slot s (s < S) the lanes of block B whose plane
row is r0(B) + s (r0 = the row of lane 0) and that hold a pixel; slot 7 every
lane (pass 1).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128
HERE = Path(__file__).parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DW = _load("dwconv2d_cm_pack", HERE.parent / "dwconv2d_cm" / "pack.py")
_S2 = _load("conv2d_cm_s2_pack", HERE.parent / "conv2d_cm_s2" / "pack.py")


class _Plan:
    def __init__(self, params: dict[str, int]) -> None:
        self.params = params


def in_plan(p: Any) -> _Plan:
    return _Plan({"h": int(p["h"]), "w": int(p["w"]), "pad": 1})


def s2_plan(p: Any) -> _Plan:
    return _Plan({"cin": int(p["channels"]), "ho": int(p["h"]) // 2, "wo": int(p["w"]) // 2})


class CmPlane:
    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return _DW.cm_plane.rows(shape, in_plan(plan.params))

    def to_rows(self, a: Any, plan: Any) -> Any:
        return _DW.cm_plane.to_rows(a, in_plan(plan.params))

    def from_rows(self, r: Any, plan: Any, shape: tuple[int, ...]) -> Any:
        return _DW.cm_plane.from_rows(r, in_plan(plan.params), shape)


class PhaseSplit:
    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return _S2.phase_split.rows(shape, s2_plan(plan.params))

    def to_rows(self, a: Any, plan: Any) -> Any:
        return _S2.phase_split.to_rows(a, s2_plan(plan.params))

    def from_rows(self, r: Any, plan: Any, shape: tuple[int, ...]) -> Any:
        return _S2.phase_split.from_rows(r, s2_plan(plan.params), shape)


def mask_bits(plan: Any) -> bytes:
    """nbq FP32-sized rows, R_MASK slots in the first 128 bytes."""
    p = plan.params
    ho, wo = int(p["h"]) // 2, int(p["w"]) // 2
    q = wo + 1
    nbq = _S2.nbq(s2_plan(p).params)
    s_count = 2 + (q < LANES)
    rows = np.zeros((nbq, 4 * LANES), dtype=np.uint8)
    for b in range(nbq):
        e = LANES * b + np.arange(LANES)
        row = e // q - 1
        jo = e % q - 1
        pixel = (row >= 0) & (row < ho) & (jo >= 0) & (jo < wo)
        r0 = (LANES * b) // q - 1
        slots = np.zeros((8, LANES), dtype=bool)
        for s in range(s_count):
            slots[s] = pixel & (row == r0 + s)
        assert not np.any(pixel & ~slots[:s_count].any(axis=0))
        slots[7] = True
        rows[b, : 8 * LANES // 8] = np.packbits(slots, axis=1, bitorder="little").ravel()
    return rows.tobytes()


cm_plane = CmPlane()
phase_split = PhaseSplit()
