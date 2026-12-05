"""groupnorm_mish_tm's layouts, loaded by path: ``gn_rows`` (x, y) and
``gn_vec`` (gamma, beta, scale, bias).

``w64 = 0`` (the default): row-major, the harness's own layout (x row ``t *
tiles + j``, a vector ``tiles`` rows).

``w64 = W > 0``: P64, conv2d_tm_c64's ``pixels64`` for ``channels <= 64``. The
logical x is still ``[T, channels]`` with ``T = H * W`` pixels (row-major
``h * W + w``); it is stored two pixels a row, row ``h * w2 + w // 2``, lanes
``64 (w % 2) + c``, ``w2 = ceil(W / 2)``. An odd W leaves each image row's
last upper half a pad pixel: it holds ``PAD_JUNK`` here, as conv2d_tm_c64's
output holds the conv one column past the edge, so a kernel that counts it
fails. A vector is one row with lane ``c`` and ``64 + c`` both channel ``c``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_harness.packing import DEFAULT

LANES = 128
HALF = 64
PAD_JUNK = 3.0

Array = Any


def _w64(plan: Any) -> int:
    return int(plan.params.get("w64", 0))


class GnRows:
    """x and y: row-major, or P64 when ``w64 > 0``."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        w = _w64(plan)
        if not w:
            return DEFAULT.rows(shape, plan)
        return int(shape[0]) // w * ((w + 1) // 2)

    def to_rows(self, a: Array, plan: Any) -> Array:
        w = _w64(plan)
        if not w:
            return DEFAULT.to_rows(a, plan)
        a = np.asarray(a, dtype=np.float64)
        t, c = a.shape
        h, w2 = t // w, (w + 1) // 2
        out = np.zeros((h, 2 * w2, HALF))
        out[:, :w, :c] = a.reshape(h, w, c)
        if w % 2:
            out[:, w, :] = PAD_JUNK
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        w = _w64(plan)
        if not w:
            return DEFAULT.from_rows(r, plan, shape)
        t, c = (int(n) for n in shape)
        return np.asarray(r).reshape(t // w, -1, HALF)[:, :w, :c].reshape(t, c)


class GnVec:
    """A per-channel vector: row-major, or one row in both halves when ``w64 > 0``."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return 1 if _w64(plan) else DEFAULT.rows(shape, plan)

    def to_rows(self, a: Array, plan: Any) -> Array:
        if not _w64(plan):
            return DEFAULT.to_rows(a, plan)
        a = np.asarray(a, dtype=np.float64)
        out = np.zeros((1, LANES))
        out[0, : a.shape[0]] = a
        out[0, HALF : HALF + a.shape[0]] = a
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        if not _w64(plan):
            return DEFAULT.from_rows(r, plan, shape)
        return np.asarray(r)[0, : int(shape[0])]


gn_rows = GnRows()
gn_vec = GnVec()
