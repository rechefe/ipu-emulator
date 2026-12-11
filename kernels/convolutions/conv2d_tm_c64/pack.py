"""conv2d_tm_c64's weight blocks (``conv2d_tm_c64_weights``), loaded by path.

x, r and y are the family's ``pixels64`` (``kernels/convolutions/pack.py``):
P64 for ``c <= 64``; one pixel a row (conv2d_tm's layout, the stage exit's
output) for ``64 < c <= 128``.

``wb`` is conv2d_tm's logical tensor ``[cout, cin * kh * kw + 1]`` (torch's
weight flattened, the bias last). Stored for ``g`` output pixels a row
(``g = 2`` when ``cout <= 64``) over the group's union window,
``kwu = kw + (g - 1) sw`` columns::

    row 0                              lane j = b[j] (g = 2: and lane 64 + j)
    row 1 + (dh * kwu + c) * 64 + i    lane j = w[j, i, dh, c]       (c < kw)
                                       lane 64 + j = w[j, i, dh, c - sw]  (g = 2, 0 <= c - sw < kw)

zero elsewhere (past cin, past cout, a column outside that pixel's window).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64

Array = Any


def group(cout: int) -> int:
    """Output pixels an accumulator row: 2 when they fit in half the lanes."""
    return 2 if cout <= HALF else 1


class Conv2dTmC64Weights:
    """``wb`` as rows ``[bias | dh, union column, i]``, ``g`` pixels in the lanes."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        _, kh, kw, sw = _geometry(plan)
        kwu = kw + (group(int(shape[0])) - 1) * sw
        return 1 + kh * kwu * HALF

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin, kh, kw, sw = _geometry(plan)
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        g = group(cout)
        kwu = kw + (g - 1) * sw
        w = a[:, :-1].reshape(cout, cin, kh, kw)
        out = np.zeros((1 + kh * kwu * HALF, LANES))
        taps = out[1:].reshape(kh, kwu, HALF, LANES)
        for k in range(g):  # pixel k of the group: lanes 64 k .., columns k sw ..
            lanes = slice(k * HALF, k * HALF + cout)
            out[0, lanes] = a[:, -1]
            # (j, i, dh, dw) -> (dh, dw, i, j)
            taps[:, k * sw : k * sw + kw, :cin, lanes] = w.transpose(2, 3, 1, 0)
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin, kh, kw, sw = _geometry(plan)
        cout = int(shape[0])
        kwu = kw + (group(cout) - 1) * sw
        r = np.asarray(r)
        taps = r[1:].reshape(kh, kwu, HALF, LANES)[:, :kw, :cin, :cout]
        w = taps.transpose(3, 2, 0, 1).reshape(cout, -1)
        return np.concatenate([w, r[0, :cout, None]], axis=1)


def _geometry(plan: Any) -> tuple[int, int, int, int]:
    p = plan.params
    return int(p["cin"]), int(p["kh"]), int(p["kw"]), int(p["sw"])


conv2d_tm_c64_weights = Conv2dTmC64Weights()
