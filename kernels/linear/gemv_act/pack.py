"""gemv_act's weight layout (``pack = "gemv_weights"``), loaded by path, and
the host helper that concatenates several linears sharing one input.

The torch ``Linear`` weight ``w[out, in]`` is laid out one 128-lane row per
(output tile ``ot``, input feature ``i``), output feature ``o`` in lane
``o % 128``:

    row ot * in + i,  lane j  =  w[ot * 128 + j, i]

zero past ``out``. One output tile reads its ``in`` rows in order, input
feature fastest -- the order its x scalars are consumed in -- and the next
tile's rows follow, so the weight pointer only ever steps by one within a
batch row. The host packs the constant weight once (plus one spare row:
``[tables] w.overhead_rows``, the last prefetch of a batch row).

``concat_linears`` builds the one call that replaces several linears with the
same input (DP3's 12 FiLM cond encoders all read ``mish(cond)``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ipu_isa.geometry import LANES

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


class GemvWeights:
    """``(out, in)`` as rows ``(ot, i)``, the output features in lanes."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        """``ceil(out / 128) * in`` rows."""
        out, inp = _dims(shape)
        return _tiles(out) * inp

    def to_rows(self, a: Array, plan: object) -> Array:
        out, inp = _dims(a.shape)
        ct = _tiles(out)
        padded = np.zeros((ct * LANES, inp), dtype=np.float64)
        padded[:out] = a
        return padded.reshape(ct, LANES, inp).transpose(0, 2, 1).reshape(-1, LANES)

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        out, inp = _dims(shape)
        ct = _tiles(out)
        a = np.asarray(r).reshape(ct, inp, LANES).transpose(0, 2, 1)
        return a.reshape(ct * LANES, inp)[:out]


def _dims(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 2:
        raise ValueError(f"gemv_weights lays out (out, in), not {tuple(shape)}")
    out, inp = (int(d) for d in shape)
    return out, inp


gemv_weights = GemvWeights()


def concat_linears(
    weights: Sequence[Array], biases: Sequence[Array]
) -> tuple[Array, Array, list[tuple[int, int]]]:
    """One ``(w, b)`` for several linears that read the same input.

    ``weights[k]`` is ``[out_k, in]`` (all the same ``in``), ``biases[k]`` is
    ``[out_k]``. Returns ``w_cat [sum out_k, in]``, ``b_cat [sum out_k]`` and,
    per linear, ``(first_row, rows)`` of its output inside one batch row of
    ``y`` (``y`` row ``b * ceil(sum out_k / 128) + first_row``...). Every
    ``out_k`` must be a multiple of 128 so each linear owns whole ``y`` rows
    (DP3: 2C = 1024, 2048, 4096): a consumer then reads its slice in place,
    with no copy; ``gemv_weights`` packs ``w_cat`` like any weight.
    """
    if len(weights) != len(biases) or not weights:
        raise ValueError("concat_linears: one bias per weight, at least one")
    inp = weights[0].shape[1]
    spans: list[tuple[int, int]] = []
    row = 0
    for w, b in zip(weights, biases, strict=True):
        out = w.shape[0]
        if w.shape[1] != inp or b.shape != (out,):
            raise ValueError(f"concat_linears: {w.shape} / {b.shape} do not match in = {inp}")
        if out % LANES:
            raise ValueError(f"concat_linears: out = {out} is not a multiple of {LANES}")
        spans.append((row, out // LANES))
        row += out // LANES
    return np.concatenate(weights, axis=0), np.concatenate(biases), spans
