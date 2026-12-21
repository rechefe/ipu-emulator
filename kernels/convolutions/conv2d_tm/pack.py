"""conv2d_tm's weight layout (``pack = "conv2d_tm_weights"``), loaded by path,
and the host helpers that build its ``wb`` input from a torch conv (+ BN).

``wb`` is one logical tensor ``[cout, cin * kh * kw + 1]``: torch's Conv2d
weight flattened in torch order (``w.reshape(cout, -1)``: i, then kh, then kw)
with the bias appended as the last column. It is stored one 128-lane row per
MAC word, output channel ``o`` in lane ``o % 128``, one block per output tile
``ot``::

    row ot * WB                                lane j = b[ot*128 + j]
    row ot * WB + 1 + (dh * kw + dw) * cin + i lane j = w[ot*128 + j, i, dh, dw]

``WB = kh * kw * cin + 1`` (the derived ``wblock``), zero past ``cout``. An
output pixel's taps in range are contiguous runs of a block (one per kernel
row, input channel fastest), in the order the program walks them; the bias
row heads the block so one pointer reaches both.

Host helpers (plain numpy, float64 in, float32-ready out):

* :func:`fold_batchnorm` -- eval-mode BatchNorm2d (or FrozenBatchNorm2d) after
  a conv folded into its weight and bias: ``w' = w * g / sqrt(var + eps)``,
  ``b' = (b - mean) * g / sqrt(var + eps) + beta``.
* :func:`pack_wb` -- ``(w [cout, cin, kh, kw], b [cout] or None)`` -> ``wb``.
* :func:`im2col` -- the image's patches ``[h_out * w_out, cin * kh * kw]`` in
  ``wb``'s column order, so ``patches @ wb[:, :-1].T + wb[:, -1]`` is the conv
  (pixel-major): the cin = 3 stem as a token-major GEMM with the 147 patch
  features in the reduction (one token a pixel, cout in the lanes).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128

Array = Any


def _tiles(n: int) -> int:
    return -(-n // LANES)


def fold_batchnorm(w: Array, b: Array | None, bn: tuple, eps: float = 1e-5) -> tuple[Array, Array]:
    """The conv ``(w, b)`` with the BatchNorm ``bn = (gamma, beta, mean, var)``
    that follows it folded in."""
    gamma, beta, mean, var = bn
    w = np.asarray(w, dtype=np.float64)
    scale = np.asarray(gamma, dtype=np.float64) / np.sqrt(np.asarray(var, dtype=np.float64) + eps)
    bias = np.zeros(w.shape[0]) if b is None else np.asarray(b, dtype=np.float64)
    folded_b = (bias - np.asarray(mean, dtype=np.float64)) * scale + np.asarray(
        beta, dtype=np.float64
    )
    return w * scale[:, None, None, None], folded_b


def pack_wb(w: Array, b: Array | None = None) -> Array:
    """``wb [cout, cin * kh * kw + 1]``: the flattened weight, then the bias."""
    w = np.asarray(w, dtype=np.float64)
    cout = w.shape[0]
    bias = np.zeros(cout) if b is None else np.asarray(b, dtype=np.float64)
    return np.concatenate([w.reshape(cout, -1), bias[:, None]], axis=1)


def im2col(x: Array, kh: int, kw: int, stride: tuple[int, int], pad: tuple[int, int]) -> Array:
    """``x [h_in, w_in, cin]`` -> ``[h_out * w_out, cin * kh * kw]``: per output
    pixel (row-major) its zero-padded window, flattened (i, dh, dw) as torch
    flattens a Conv2d weight. ``stride = (sh, sw)``, ``pad = (ph, pw)``."""
    (sh, sw), (ph, pw) = stride, pad
    x = np.asarray(x, dtype=np.float64)
    h_in, w_in, cin = x.shape
    h_out = (h_in + 2 * ph - kh) // sh + 1
    w_out = (w_in + 2 * pw - kw) // sw + 1
    xp = np.zeros((h_in + 2 * ph + kh, w_in + 2 * pw + kw, cin))
    xp[ph : ph + h_in, pw : pw + w_in] = x
    cols = np.empty((h_out, w_out, cin, kh, kw))
    for dh in range(kh):
        for dw in range(kw):
            cols[..., dh, dw] = xp[dh : dh + sh * h_out : sh, dw : dw + sw * w_out : sw][
                :h_out, :w_out
            ]
    return cols.reshape(h_out * w_out, cin * kh * kw)


def split_wb(wb: Array, cin: int, kh: int, kw: int) -> tuple[Array, Array]:
    """``wb`` back to torch's ``(w [cout, cin, kh, kw], b [cout])``."""
    wb = np.asarray(wb)
    return wb[:, :-1].reshape(wb.shape[0], cin, kh, kw), wb[:, -1]


class Conv2dTmWeights:
    """``wb`` as rows ``(ot, [bias | dh, dw, i])``, the output channels in lanes."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        cin, kh, kw = _geometry(plan)
        return _tiles(int(shape[0])) * (kh * kw * cin + 1)

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin, kh, kw = _geometry(plan)
        cout = a.shape[0]
        ct = _tiles(cout)
        w, b = split_wb(np.asarray(a, dtype=np.float64), cin, kh, kw)
        padded_w = np.zeros((ct * LANES, cin, kh, kw))
        padded_w[:cout] = w
        padded_b = np.zeros(ct * LANES)
        padded_b[:cout] = b
        # (ot, j, i, dh, dw) -> (ot, dh, dw, i, j)
        taps = padded_w.reshape(ct, LANES, cin, kh, kw).transpose(0, 3, 4, 2, 1)
        taps = taps.reshape(ct, kh * kw * cin, LANES)
        blocks = np.concatenate([padded_b.reshape(ct, 1, LANES), taps], axis=1)
        return blocks.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin, kh, kw = _geometry(plan)
        cout = int(shape[0])
        ct = _tiles(cout)
        blocks = np.asarray(r).reshape(ct, kh * kw * cin + 1, LANES)
        b = blocks[:, 0].reshape(-1)[:cout]
        taps = blocks[:, 1:].reshape(ct, kh, kw, cin, LANES).transpose(0, 4, 3, 1, 2)
        w = taps.reshape(ct * LANES, cin, kh, kw)[:cout]
        return pack_wb(w, b)


def _geometry(plan: Any) -> tuple[int, int, int]:
    p = plan.params
    return int(p["cin"]), int(p["kh"]), int(p["kw"])


conv2d_tm_weights = Conv2dTmWeights()
