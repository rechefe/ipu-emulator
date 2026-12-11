"""conv_transpose2d_tm's weight and bias layouts.

``conv_transpose2d_tm_weights``: torch's ``ConvTranspose2d`` weight
``w[cin, cout, k, k]`` as one 128-lane row per (sub-pixel ``dy, dx``, output
tile ``ot``, input channel ``i``), output channel ``o`` in lane ``o % 128``:

    row ((dy * k + dx) * ct_out + ot) * cin + i,  lane j  =  w[i, ot*128 + j, dy, dx]

``conv_transpose2d_tm_bias``: ``b[cout]`` repeated per sub-pixel, row
``(dy * k + dx) * ct_out + ot`` (the program's bias row is its run index).
Zero past ``cout``. Loaded by path from this kernel's folder.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_isa.geometry import LANES

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


class ConvTranspose2dTmWeights:
    """``(cin, cout, k, k)`` as rows ``(dy, dx, ot, i)``, the output channels in lanes."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        cin, cout, kh, kw = (int(d) for d in shape)
        return kh * kw * _tiles(cout) * cin

    def to_rows(self, a: Array, plan: object) -> Array:
        cin, cout, kh, kw = a.shape
        ct = _tiles(cout)
        padded = np.zeros((cin, ct * LANES, kh, kw), dtype=np.float64)
        padded[:, :cout] = a
        split = padded.reshape(cin, ct, LANES, kh, kw)  # (i, ot, j, dy, dx)
        return split.transpose(3, 4, 1, 0, 2).reshape(-1, LANES)

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cin, cout, kh, kw = (int(d) for d in shape)
        ct = _tiles(cout)
        split = np.asarray(r).reshape(kh, kw, ct, cin, LANES).transpose(3, 2, 4, 0, 1)
        return split.reshape(cin, ct * LANES, kh, kw)[:, :cout]


class ConvTranspose2dTmBias:
    """``(cout,)`` as ``k * k`` copies of its ``ct_out`` rows."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        (cout,) = (int(d) for d in shape)
        k = int(plan.params["k"])
        return k * k * _tiles(cout)

    def to_rows(self, a: Array, plan: Any) -> Array:
        (cout,) = a.shape
        k = int(plan.params["k"])
        ct = _tiles(cout)
        padded = np.zeros(ct * LANES, dtype=np.float64)
        padded[:cout] = a
        return np.tile(padded.reshape(ct, LANES), (k * k, 1))

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        (cout,) = (int(d) for d in shape)
        ct = _tiles(cout)
        return np.asarray(r)[:ct].reshape(-1)[:cout]


conv_transpose2d_tm_weights = ConvTranspose2dTmWeights()
conv_transpose2d_tm_bias = ConvTranspose2dTmBias()
