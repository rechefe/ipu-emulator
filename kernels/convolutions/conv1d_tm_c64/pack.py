"""conv1d_tm_c64's weight and bias layouts, loaded by path.

``conv1d_tm_c64_weights``: the torch ``Conv1d`` weight ``w[cout, cin, k]``
(cout <= 64) as one 128-lane row per (union tap ``d``, input channel ``i``),
``d = 0 .. ku - 1``, ``ku = k + stride``:

    row d * cin + i,  lane j       =  w[j, i, d]           (0 <= d < k)
                      lane 64 + j  =  w[j, i, d - stride]  (0 <= d - stride < k)

zero elsewhere and past cout. Lanes 0-63 accumulate output step t, lanes
64-127 step t + 1: one x scalar x[t * stride + d - pad] is tap d of the first
and tap d - stride of the second.

``conv1d_tm_c64_bias``: ``b[cout]`` as one row, lanes o and 64 + o.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_isa.geometry import LANES

Array = Any
HALF = LANES // 2


def _stride(plan: object) -> int:
    return int(plan.params["stride"])  # type: ignore[attr-defined]


def _dims(shape: tuple[int, ...]) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise ValueError(f"conv1d_tm_c64_weights lays out (cout, cin, k), not {tuple(shape)}")
    cout, cin, k = (int(d) for d in shape)
    if cout > HALF:
        raise ValueError(f"conv1d_tm_c64_weights holds cout <= {HALF}, not {cout}")
    return cout, cin, k


class Conv1dTmC64Weights:
    """``(cout, cin, k)`` as rows ``(d, i)``, the step pair's channels in the halves."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        """``(k + stride) * cin`` rows."""
        _, cin, k = _dims(shape)
        return (k + _stride(plan)) * cin

    def to_rows(self, a: Array, plan: object) -> Array:
        cout, cin, k = _dims(a.shape)
        s = _stride(plan)
        out = np.zeros((k + s, cin, LANES), dtype=np.float64)
        wt = np.asarray(a, dtype=np.float64).transpose(2, 1, 0)  # (k, cin, cout)
        out[:k, :, :cout] = wt
        out[s : s + k, :, HALF : HALF + cout] = wt
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cout, cin, k = _dims(shape)
        s = _stride(plan)
        rows = np.asarray(r).reshape(k + s, cin, LANES)
        return rows[:k, :, :cout].transpose(2, 1, 0)


class Conv1dTmC64Bias:
    """``(cout,)`` as one row, in both halves."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        return 1

    def to_rows(self, a: Array, plan: object) -> Array:
        b = np.asarray(a, dtype=np.float64).reshape(-1)
        if b.size > HALF:
            raise ValueError(f"conv1d_tm_c64_bias holds cout <= {HALF}, not {b.size}")
        row = np.zeros((1, LANES), dtype=np.float64)
        row[0, : b.size] = b
        row[0, HALF : HALF + b.size] = b
        return row

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        (cout,) = (int(d) for d in shape)
        return np.asarray(r).reshape(-1, LANES)[0, :cout]


conv1d_tm_c64_weights = Conv1dTmC64Weights()
conv1d_tm_c64_bias = Conv1dTmC64Bias()
