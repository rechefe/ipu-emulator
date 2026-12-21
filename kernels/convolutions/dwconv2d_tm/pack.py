"""dwconv2d_tm's weight layout (``pack = "dwconv2d_tm_weights"``), loaded by path.

``wb`` is one logical tensor ``[C, kh * kw + 1]``: torch's depthwise weight
``[C, 1, kh, kw]`` flattened, the bias as the last column. It is stored one
block of ``kh * kw + 1`` rows per channel tile ``ct``, channel ``c`` in lane
``c % 128``::

    row ct * (kh*kw + 1)                lane j = b[128 ct + j]
    row ct * (kh*kw + 1) + 1 + dh*kw + dw  lane j = w[128 ct + j, 0, dh, dw]

zero past C. BatchNorm folds as for a dense conv (conv2d_tm's
``pack.fold_batchnorm`` takes the [C, 1, kh, kw] weight unchanged).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


def pack_wb(w: Array, b: Array | None = None) -> Array:
    """``wb [C, kh * kw + 1]`` from torch's ``(w [C, 1, kh, kw], b [C])``."""
    w = np.asarray(w, dtype=np.float64)
    c = w.shape[0]
    bias = np.zeros(c) if b is None else np.asarray(b, dtype=np.float64)
    return np.concatenate([w.reshape(c, -1), bias[:, None]], axis=1)


class DwConv2dTmWeights:
    """``wb`` as rows ``(ct, [bias | dh, dw])``, the channels in lanes."""

    def rows(self, shape: tuple[int, ...], plan: Any = None) -> int:
        return _tiles(int(shape[0])) * int(shape[1])

    def to_rows(self, a: Array, plan: Any) -> Array:
        c, n = a.shape
        ct = _tiles(c)
        padded = np.zeros((ct * LANES, n))
        padded[:c] = a
        cols = np.concatenate([padded[:, -1:], padded[:, :-1]], axis=1)  # bias first
        return cols.reshape(ct, LANES, n).transpose(0, 2, 1).reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        c, n = (int(d) for d in shape)
        ct = _tiles(c)
        cols = np.asarray(r).reshape(ct, n, LANES).transpose(0, 2, 1).reshape(ct * LANES, n)[:c]
        return np.concatenate([cols[:, 1:], cols[:, :1]], axis=1)


dwconv2d_tm_weights = DwConv2dTmWeights()
