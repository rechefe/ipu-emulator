"""conv1x1_tm_c64's weight rows (``conv1x1_tm_c64_weights``), loaded by path.
y is the family's ``pixels64`` (``kernels/convolutions/pack.py``, conv2d_tm_c64's P64).

``wb`` is conv2d_tm's logical tensor ``[cout, cin + 1]`` (torch's 1x1 weight
flattened, the bias last). Stored one row per (input tile ``t``, output
``o``), the dot orientation (input channels in the lanes)::

    row t * r + o      lane i = w[o, 128 t + i]     (o < r = max(cout, 3))
    row ct * r         row 0 again (the last tile's prefetch: the next pair's first row)
    row ct * r + 1     lanes o and 64 + o = b[o]    (the seed of both pixels)

zero past cin and for cout <= o < r.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


def lanes_r(cout: int) -> int:
    """Output words a tile: cout, at least 3 (the loop's first and last pair are peeled)."""
    return max(int(cout), 3)


class Conv1x1TmC64Weights:
    """``wb [cout, cin + 1]`` as rows ``(t, o)``, the repeated row 0, the bias row."""

    def rows(self, shape: tuple[int, ...], plan: Any = None) -> int:
        cout, cols = (int(n) for n in shape)
        return _tiles(cols - 1) * lanes_r(cout) + 2

    def to_rows(self, a: Array, plan: Any = None) -> Array:
        a = np.asarray(a, dtype=np.float64)
        cout, cin = a.shape[0], a.shape[1] - 1
        ct, r = _tiles(cin), lanes_r(cout)
        out = np.zeros((ct * r + 2, LANES))
        w = np.zeros((cout, ct * LANES))
        w[:, :cin] = a[:, :-1]
        macs = out[: ct * r].reshape(ct, r, LANES)
        macs[:, :cout] = w.reshape(cout, ct, LANES).transpose(1, 0, 2)
        out[ct * r] = out[0]
        out[ct * r + 1, :cout] = a[:, -1]
        out[ct * r + 1, HALF : HALF + cout] = a[:, -1]
        return out

    def from_rows(self, rows: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cout, cols = (int(n) for n in shape)
        cin = cols - 1
        ct, r = _tiles(cin), lanes_r(cout)
        rows = np.asarray(rows)
        w = rows[: ct * r].reshape(ct, r, LANES)[:, :cout].transpose(1, 0, 2).reshape(cout, -1)
        return np.concatenate([w[:, :cin], rows[ct * r + 1, :cout, None]], axis=1)


conv1x1_tm_c64_weights = Conv1x1TmC64Weights()
