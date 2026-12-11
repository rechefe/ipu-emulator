"""dwconv2d_cm's stored layouts (``pack = "cm_plane"``, pwconv2d_cm's, and
``"dw_cm_weights"``) and its R_MASK scratch (``bytes = "pack.py:mask_bits"``),
loaded by path.

``cm_plane [c, h, w]``, ``geometry``, ``pixel_index`` and ``mask_bits`` are the
shared :mod:`ipu_kernels.pack.cm_plane`'s (maxpool2d_cm_cps in pooling writes
the plane too), re-exported for this family's kernels that load this file.

``dw_cm_weights [channels, k * k + 1]`` (torch's weight flattened, then the
bias): one row a channel; one zero row follows (the last weight prefetch).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_kernels.pack.cm_plane import cm_plane, geometry, mask_bits, pixel_index

__all__ = ["cm_plane", "dw_cm_weights", "geometry", "mask_bits", "pixel_index"]

LANES = 128

Array = Any


class DwCmWeights:
    """``wb`` as one row a channel (+ one zero row)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return int(shape[0]) + 1

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        out = np.zeros((a.shape[0] + 1, LANES))
        out[: a.shape[0], : a.shape[1]] = a
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        c, n = (int(s) for s in shape)
        return np.asarray(r)[:c, :n]


dw_cm_weights = DwCmWeights()
