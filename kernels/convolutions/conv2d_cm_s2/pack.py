"""conv2d_cm_s2's packs, loaded by path.

``x [cin, 2 ho, 2 wo]`` (``phase_split``): 4 lead rows, then the phase planes
X00, X01, X10, X11 (X_ab[c, io, jo] = x[c, 2 io + a, 2 jo + b]), each cin
cm planes of y's geometry (dwconv2d_cm's ``cm_plane`` at h = ho, w = wo, pad
1: pitch Q = wo + 1, nbq rows a channel, the ring zero).

``wb [cout, 9 cin + 1]`` (``s2_weights``): two rows (R0, R1) a (o, chunk);
chunk 0 holds the first ``cin - 28 (nch - 1)`` channels, the others 28;
w[o, c, tap T] at lane 9 c' + T (T in the program's order, ``TAPS``), the
bias at lane 255 of chunk 0.

``y [cout, ho, wo]`` (``cm_plane_out``): the cm plane at pad 1.
``m`` (``mask_bits``): 4 lead rows, then R_MASK slot 0 of each y block.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128
LEAD = 4
CHUNK = 28
#: (dh, dw) of the program's taps T0..T8
TAPS = ((1, 1), (1, 0), (1, 2), (0, 1), (2, 1), (0, 0), (0, 2), (2, 0), (2, 2))

_spec = importlib.util.spec_from_file_location(
    "dwconv2d_cm_pack", Path(__file__).parent.parent / "dwconv2d_cm" / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)

Array = Any


class _Plan:
    def __init__(self, params: dict[str, int]) -> None:
        self.params = params


def out_plan(p: Any) -> _Plan:
    """y's (and every phase plane's) cm plane geometry."""
    return _Plan({"h": int(p["ho"]), "w": int(p["wo"]), "pad": 1})


def nbq(p: Any) -> int:
    return _PACK.geometry(out_plan(p).params)["nb"]


def chunks(cin: int) -> list[range]:
    """The weight chunks' channel ranges: the remainder first, then 28s."""
    nch = -(-cin // CHUNK)
    first = cin - CHUNK * (nch - 1)
    return [range(0, first)] + [
        range(first + CHUNK * k, first + CHUNK * (k + 1)) for k in range(nch - 1)
    ]


class PhaseSplit:
    """``x`` as 4 lead rows + the four phase planes' cm planes."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return LEAD + 4 * int(shape[0]) * nbq(plan.params)

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        plane = _PACK.cm_plane
        op = out_plan(plan.params)
        parts = [np.zeros((LEAD, LANES))]
        for ph_a in (0, 1):
            for ph_b in (0, 1):
                parts.append(plane.to_rows(a[:, ph_a::2, ph_b::2], op))
        # order 00, 01, 10, 11
        return np.concatenate(parts)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        c, h, w = (int(n) for n in shape)
        op = out_plan(plan.params)
        n = c * nbq(plan.params)
        out = np.zeros((c, h, w))
        r = np.asarray(r)
        for k, (ph_a, ph_b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            rows = r[LEAD + k * n : LEAD + (k + 1) * n]
            out[:, ph_a::2, ph_b::2] = _PACK.cm_plane.from_rows(rows, op, (c, h // 2, w // 2))
        return out


class S2Weights:
    """``wb`` as two rows a (o, chunk)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return int(shape[0]) * 2 * len(chunks(int(plan.params["cin"])))

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin = int(plan.params["cin"])
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        w = a[:, :-1].reshape(cout, cin, 3, 3)
        ch = chunks(cin)
        out = np.zeros((cout, len(ch), 2 * LANES))
        for k, rng in enumerate(ch):
            for cl, c in enumerate(rng):
                for t, (dh, dw) in enumerate(TAPS):
                    out[:, k, 9 * cl + t] = w[:, c, dh, dw]
        out[:, 0, 2 * LANES - 1] = a[:, -1]
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin = int(plan.params["cin"])
        cout = int(shape[0])
        ch = chunks(cin)
        rows = np.asarray(r).reshape(cout, len(ch), 2 * LANES)
        w = np.zeros((cout, cin, 3, 3))
        for k, rng in enumerate(ch):
            for cl, c in enumerate(rng):
                for t, (dh, dw) in enumerate(TAPS):
                    w[:, c, dh, dw] = rows[:, k, 9 * cl + t]
        return np.concatenate([w.reshape(cout, -1), rows[:, 0, -1:]], axis=1)


class CmPlaneOut:
    """``y [cout, ho, wo]`` as the cm plane at pad 1."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return _PACK.cm_plane.rows(shape, out_plan(plan.params))

    def to_rows(self, a: Array, plan: Any) -> Array:
        return _PACK.cm_plane.to_rows(a, out_plan(plan.params))

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        return _PACK.cm_plane.from_rows(r, out_plan(plan.params), shape)


def mask_bits(plan: Any) -> bytes:
    """4 zero rows, then dwconv2d_cm's rows (slot 0 = the block's pixels)."""
    rows = _PACK.mask_bits(out_plan(plan.params))
    return bytes(LEAD * 4 * LANES) + rows[: nbq(plan.params) * 4 * LANES]


phase_split = PhaseSplit()
s2_weights = S2Weights()
cm_plane_out = CmPlaneOut()
