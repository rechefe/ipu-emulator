"""conv2d_tm_agg's layouts, loaded by path: the weight rows
(``conv2d_tm_agg_weights``) and y / r (``pixels``: one pixel a row, or P64
when ``p64``).

``wb`` is conv2d_tm's logical tensor ``[cout, cin * kh * kw + 1]`` (torch's
weight flattened, the bias last). Stored one row per MAC word, the input
channels in the lanes (the dot orientation)::

    row 0                                  lane o = b[o] (p64: and lane 64 + o)
    row 1 + ((dh * kw + dw) * ct + t) * r + o   lane i = w[o, 128 t + i, dh, dw]

``ct = ceil(cin / 128)``, ``r = cout``, zero past cin. A pixel's taps in
range are contiguous runs (one per kernel row), in the order the program
walks them; the bias row heads the table.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


def _geometry(plan: Any) -> tuple[int, int, int, int]:
    p = plan.params
    return int(p["cin"]), int(p["kh"]), int(p["kw"]), int(p["p64"])


class Conv2dTmAggWeights:
    """``wb`` as rows ``[bias | dh, dw, t, o]``, the input channels in the lanes."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        cin, kh, kw, _ = _geometry(plan)
        return 1 + kh * kw * _tiles(cin) * int(shape[0])

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin, kh, kw, p64 = _geometry(plan)
        a = np.asarray(a, dtype=np.float64)
        cout, ct = a.shape[0], _tiles(cin)
        w = np.zeros((cout, ct * LANES, kh, kw))
        w[:, :cin] = a[:, :-1].reshape(cout, cin, kh, kw)
        # (o, t, i, dh, dw) -> (dh, dw, t, o, i)
        taps = w.reshape(cout, ct, LANES, kh, kw).transpose(3, 4, 1, 0, 2).reshape(-1, LANES)
        bias = np.zeros((1, LANES))
        bias[0, :cout] = a[:, -1]
        if p64:
            bias[0, HALF : HALF + cout] = a[:, -1]
        return np.concatenate([bias, taps])

    def from_rows(self, rows: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin, kh, kw, _ = _geometry(plan)
        cout, ct = int(shape[0]), _tiles(cin)
        rows = np.asarray(rows)
        taps = rows[1 : 1 + kh * kw * ct * cout].reshape(kh, kw, ct, cout, LANES)
        w = taps.transpose(3, 2, 4, 0, 1).reshape(cout, ct * LANES, kh, kw)[:, :cin]
        return np.concatenate([w.reshape(cout, -1), rows[0, :cout, None]], axis=1)


class Pixels:
    """``[h, w, c]``: one pixel a row (lanes past c zero), or P64 (two pixels
    a row, lanes 64 (w % 2) + o) when the plan's ``p64`` is set."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        h, w, _ = (int(n) for n in shape)
        return h * ((w + 1) // 2) if plan.params["p64"] else h * w

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        h, w, c = a.shape
        if plan.params["p64"]:
            out = np.zeros((h, 2 * ((w + 1) // 2), HALF))
            out[:, :w, :c] = a
            return out.reshape(-1, LANES)
        out = np.zeros((h * w, LANES))
        out[:, :c] = a.reshape(h * w, c)
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        h, w, c = (int(n) for n in shape)
        r = np.asarray(r)
        if plan.params["p64"]:
            return r.reshape(h, -1, HALF)[:, :w, :c]
        return r[: h * w, :c].reshape(h, w, c)


conv2d_tm_agg_weights = Conv2dTmAggWeights()
pixels = Pixels()
