"""conv1d_tm's weight layout (``pack = "conv1d_tm_weights"``), loaded by path.

The torch ``Conv1d`` weight ``w[cout, cin, k]`` is laid out one 128-lane row
per (output tile ``ot``, tap ``kk``, input channel ``i``), output channel ``o``
in lane ``o % 128``:

    row (ot * k + kk) * cin + i,  lane j  =  w[ot * 128 + j, i, kk]

zero past ``cout``. One output row (t, ot) then reads the rows of its block
``ot`` (``k * cin`` rows) from tap ``kmin`` to ``kend - 1`` as one contiguous
run, input channel fastest -- the order its x scalars are consumed in.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_isa.geometry import LANES

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


class Conv1dTmWeights:
    """``(cout, cin, k)`` as rows ``(ot, kk, i)``, the output channels in lanes."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        """``ceil(cout / 128) * k * cin`` rows."""
        cout, cin, k = _dims(shape)
        return _tiles(cout) * k * cin

    def to_rows(self, a: Array, plan: object) -> Array:
        cout, cin, k = _dims(a.shape)
        ct = _tiles(cout)
        padded = np.zeros((ct * LANES, cin, k), dtype=np.float64)
        padded[:cout] = a
        return padded.reshape(ct, LANES, cin, k).transpose(0, 3, 2, 1).reshape(-1, LANES)

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cout, cin, k = _dims(shape)
        ct = _tiles(cout)
        a = np.asarray(r).reshape(ct, k, cin, LANES).transpose(0, 3, 2, 1)
        return a.reshape(ct * LANES, cin, k)[:cout]


def _dims(shape: tuple[int, ...]) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise ValueError(f"conv1d_tm_weights lays out (cout, cin, k), not {tuple(shape)}")
    cout, cin, k = (int(d) for d in shape)
    return cout, cin, k


conv1d_tm_weights = Conv1dTmWeights()
