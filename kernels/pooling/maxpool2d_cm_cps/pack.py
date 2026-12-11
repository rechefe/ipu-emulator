"""maxpool2d_cm_cps's packs, loaded by path.

``x [c, 8 nbx, 128]`` (``cm_plane``, pwconv2d_cm's plane at pad 0: the
rows as they are) holds an image [c, 2 h, 4 w] (``to_sub``) as 8 sub-images a
channel, each a
cm plane in y's frame (element ``(i + 1) P + 1 + m``, ``P = w + 1``) of the
pixels ``(2 i + a, 4 m + q)``: sub-image ``k`` has ``a = 1 - k // 4`` (row
phase) and ``q = k % 4`` (column phase), S10 S11 S12 S13 S00 S01 S02 S03.
Their rows interleave: frame row ``f`` of sub-image ``k`` of channel ``c`` is
x row ``8 (c nbx + f) + k``, ``nbx = ceil((h + 1) P / 128)`` frame rows (the
last pixel's). Every other frame element holds the pixel its (row, column)
clamps to (replicate padding): the pool reads the ring only at row -1 and
column -1, where the clamped pixel lies in the same window, so the max is
torch's -inf-padded max. ``source_index`` names each element's pixel: the
host lays the stem's patches out by it (pwconv2d_cm at pad 0, ``8 nbx`` rows
of 128 a channel), so the stem writes x directly.

``y [2 c, h, w]`` (``cm_plane``): conv2d_cm_cps's x, the column-phase split
of the pooled image [c, h, 2 w] at pad 1. ``m``: its R_MASK rows
(``mask_bits``, row nb = row 0). ``cm_plane``, ``geometry``, ``pixel_index``
and ``mask_bits`` are :mod:`ipu_kernels.pack.cm_plane`'s, shared with the
channel-major convolutions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_kernels.pack.cm_plane import cm_plane as _cm_plane
from ipu_kernels.pack.cm_plane import geometry, mask_bits, pixel_index

__all__ = [
    "cm_plane",
    "from_sub",
    "geometry",
    "mask_bits",
    "nbx",
    "pixel_index",
    "source_index",
    "to_sub",
]

LANES = 128
SUB = 8

Array = Any


def nbx(p: Any) -> int:
    """x's frame rows a sub-image: up to the last pixel, (h + 1) P - 1."""
    return -(-(int(p["h"]) + 1) * (int(p["w"]) + 1) // LANES)


def source_index(p: Any) -> Array:
    """The pixel (r 4 w + col) of every x element of one channel, in x's row
    order ([8 nbx, 128]: frame row f, sub-image k at row 8 f + k)."""
    h, w = int(p["h"]), int(p["w"])
    n = nbx(p)
    e = np.arange(n * LANES)
    i, m = e // (w + 1) - 1, e % (w + 1) - 1
    k = np.arange(SUB)[:, None]
    r = np.clip(2 * i[None] + 1 - k // 4, 0, 2 * h - 1)
    col = np.clip(4 * m[None] + k % 4, 0, 4 * w - 1)
    src = (r * 4 * w + col).reshape(SUB, n, LANES)  # [k, f, lane]
    return src.transpose(1, 0, 2).reshape(SUB * n, LANES)


def to_sub(image: Array, p: Any) -> Array:
    """The image [c, 2 h, 4 w] -> x [c, 8 nbx, 128] (each element its source pixel)."""
    image = np.asarray(image)
    return image.reshape(image.shape[0], -1)[:, source_index(p)]


def from_sub(x: Array, p: Any) -> Array:
    """to_sub's inverse: the image from its pixels' own elements."""
    h, w = int(p["h"]), int(p["w"])
    n = nbx(p)
    x = np.asarray(x)
    c = x.shape[0]
    sub = x.reshape(c, n, SUB, LANES).transpose(0, 2, 1, 3).reshape(c, SUB, -1)
    out = np.zeros((c, 2 * h, 4 * w), dtype=x.dtype)
    e = pixel_index({"h": h, "w": w, "pad": 1})  # [h, w]
    for k in range(SUB):
        out[:, 1 - k // 4 :: 2, k % 4 :: 4] = sub[:, k][:, e]
    return out


class CmPlane:
    """``cm_plane`` for both tensors: x ``[c, 8 nbx, 128]`` is pwconv2d_cm's
    plane at pad 0 (pitch 128: the rows as they are, the stem's output), y
    ``[2 c, h, w]`` the pad-1 plane (dwconv2d_cm's); y's width w <= 126
    tells them apart."""

    def _flat(self, shape: tuple[int, ...]) -> bool:
        return int(shape[-1]) == LANES

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        if self._flat(shape):
            return int(shape[0]) * int(shape[1])
        return _cm_plane.rows(shape, plan)

    def to_rows(self, a: Array, plan: Any) -> Array:
        if self._flat(np.shape(a)):
            return np.asarray(a, dtype=np.float64).reshape(-1, LANES)
        return _cm_plane.to_rows(a, plan)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        if self._flat(shape):
            return np.asarray(r).reshape(tuple(int(n) for n in shape))
        return _cm_plane.from_rows(r, plan, shape)


cm_plane = CmPlane()
