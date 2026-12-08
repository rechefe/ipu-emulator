"""conv2d_tm_c64b's layouts, loaded by path: ``pixels64`` (x, r, y: conv2d_tm_c64's
P64, the same object, so the two kernels chain) and the 2x2-block weight
rows (``conv2d_tm_c64b_weights``).

``wb`` is conv2d_tm's logical tensor ``[cout, cin * 9 + 1]`` (torch's weight
flattened, the bias last), stored as::

    row 0          lane j = lane 64 + j = b[j]
    row 1 + n      MAC n of a block's walk (``walk()``): the x scalar at
                   block offset (dy, dx), input channel i; lane j the lo
                   pixel's w[j, i, dy - ly + 1, dx - lx + 1], lane 64 + j the
                   hi pixel's (0 outside that pixel's 3 x 3 window)
    row 1281       row 1 again (the last MAC's prefetch for the next block)

zero past cin and cout.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128
HALF = 64
MACS = 1280
ROWS = MACS + 2

Array = Any

_SPEC = importlib.util.spec_from_file_location(
    "conv2d_tm_c64_pack_for_c64b",
    Path(__file__).resolve().parent.parent / "conv2d_tm_c64" / "pack.py",
)
_C64 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_C64)

pixels64 = _C64.pixels64

A, B, D, E = (0, 0), (0, 1), (1, 0), (1, 1)  # the block's pixels (row, column)


def walk() -> list[tuple[int, int, int, tuple[int, int], tuple[int, int]]]:
    """(dy, dx, i, lo pixel, hi pixel) of each MAC, in the program's order."""
    out = []
    for s in (0, 1):  # VA = (a | d): lanes 64..255 of X(y, p - 1) ++ X(y, p)
        out += [(s, lane // HALF - 2, lane % HALF, A, D) for lane in range(64, 256)]
    for s in (0, 1):  # VB = (e | b): lanes 191..0 of X(y, p) ++ X(y, p + 1)
        out += [(s, lane // HALF, lane % HALF, E, B) for lane in range(191, -1, -1)]
    for dy, lo, hi in ((-1, A, B), (2, D, E)):  # H1 = (a | b), H2 = (d | e)
        out += [(dy, 2, lane, lo, hi) for lane in range(HALF - 1, -1, -1)]  # seg b: X(y, p + 1) lo
        out += [(dy, lane // HALF - 2, lane % HALF, lo, hi) for lane in range(64, 256)]
    assert len(out) == MACS
    return out


def _tap(dy, dx, pixel):
    dh, dw = dy - pixel[0] + 1, dx - pixel[1] + 1
    return (dh, dw) if 0 <= dh < 3 and 0 <= dw < 3 else None


class Conv2dTmC64bWeights:
    """``wb`` as rows ``[bias | the walk's MAC rows | row 1]``."""

    def rows(self, shape: tuple[int, ...], plan: Any = None) -> int:
        return ROWS

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin = int(plan.params["cin"])
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        w = a[:, :-1].reshape(cout, cin, 3, 3)
        out = np.zeros((ROWS, LANES))
        out[0, :cout] = out[0, HALF : HALF + cout] = a[:, -1]
        for n, (dy, dx, i, lo, hi) in enumerate(walk()):
            if i >= cin:
                continue
            for half, pixel in ((0, lo), (HALF, hi)):
                tap = _tap(dy, dx, pixel)
                if tap is not None:
                    out[1 + n, half : half + cout] = w[:, i, tap[0], tap[1]]
        out[MACS + 1] = out[1]
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin = int(plan.params["cin"])
        cout = int(shape[0])
        r = np.asarray(r)
        w = np.zeros((cout, cin, 3, 3))
        for n, (dy, dx, i, lo, _) in enumerate(walk()):
            tap = _tap(dy, dx, lo)
            if i < cin and tap is not None:
                w[:, i, tap[0], tap[1]] = r[1 + n, :cout]
        return np.concatenate([w.reshape(cout, -1), r[0, :cout, None]], axis=1)


conv2d_tm_c64b_weights = Conv2dTmC64bWeights()
