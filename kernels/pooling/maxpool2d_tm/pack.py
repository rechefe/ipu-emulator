"""maxpool2d_tm's layouts, loaded by path: ``pixels64`` (y: conv2d_tm_c64's
P64, so layer1 reads the pool's output as it is) and ``pixels_in`` (x: one
pixel a row, or P64 when ``x_p64``: conv2d_tm_c3's stem output).

``pixels64`` lays out a pixel-major image ``[h, w, c]``:

* ``c <= 64`` (P64): two horizontally adjacent pixels a row, row
  ``h * w2 + w // 2``, lanes ``64 (w % 2) + ch``, ``w2 = ceil(w / 2)``; an odd
  width leaves each image row's last upper half a pad pixel. Zero past ``c``.
* ``64 < c <= 128``: one pixel a row, row ``h * w + w`` (the row-major default).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64

Array = Any


class Pixels64:
    """``[h, w, c]``: two pixels a row when ``c <= 64``, else one."""

    def rows(self, shape: tuple[int, ...], plan: Any = None) -> int:
        h, w, c = (int(n) for n in shape)
        return h * ((w + 1) // 2) if c <= HALF else h * w

    def to_rows(self, a: Array, plan: Any = None) -> Array:
        a = np.asarray(a, dtype=np.float64)
        h, w, c = a.shape
        if c > HALF:
            out = np.zeros((h * w, LANES))
            out[:, :c] = a.reshape(h * w, c)
            return out
        out = np.zeros((h, 2 * ((w + 1) // 2), HALF))
        out[:, :w, :c] = a
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        h, w, c = (int(n) for n in shape)
        r = np.asarray(r)
        if c > HALF:
            return r[: h * w, :c].reshape(h, w, c)
        return r.reshape(h, -1, HALF)[:, :w, :c]


pixels64 = Pixels64()


class PixelsIn:
    """x ``[h, w, c]``: one pixel a row (row ``h * w + w``, the row-major
    default: gemm_tm's stem output), or P64 when ``x_p64`` (conv2d_tm_c3's
    stem output, c <= 64)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        h, w, _ = (int(n) for n in shape)
        return h * ((w + 1) // 2) if plan.params["x_p64"] else h * w

    def to_rows(self, a: Array, plan: Any) -> Array:
        if plan.params["x_p64"]:
            return pixels64.to_rows(a, plan)
        a = np.asarray(a, dtype=np.float64)
        h, w, c = a.shape
        out = np.zeros((h * w, LANES))
        out[:, :c] = a.reshape(h * w, c)
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        if plan.params["x_p64"]:
            return pixels64.from_rows(r, plan, shape)
        h, w, c = (int(n) for n in shape)
        return np.asarray(r)[: h * w, :c].reshape(h, w, c)


pixels_in = PixelsIn()
