"""dwconv2d_cm's stored layouts (``pack = "cm_plane"``, pwconv2d_cm's, and
``"dw_cm_weights"``) and its R_MASK scratch (``bytes = "pack.py:mask_bits"``),
loaded by path.

``cm_plane [c, h, w]``: channel ``c`` is a block of ``nb`` rows (the flattened
plane, 128 elements a row) holding pixel ``(i, j)`` at ``(i + pad) * pitch +
pad + j``, ``pitch = w + pad``, zero elsewhere (the pad ring).

``dw_cm_weights [channels, k * k + 1]`` (torch's weight flattened, then the
bias): one row a channel; one zero row follows (the last weight prefetch).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128

Array = Any


def geometry(p: Any) -> dict[str, int]:
    """pitch, the plane's first pixel element and nb (rows a channel)."""
    h, w, pad = int(p["h"]), int(p["w"]), int(p["pad"])
    pitch = w + pad
    return {"pad": pad, "pitch": pitch, "nb": -(-((h + 2 * pad) * pitch + pad) // LANES)}


def pixel_index(p: Any) -> Array:
    """The plane element of every pixel, [h, w]."""
    g = geometry(p)
    i = np.arange(int(p["h"]))[:, None] + g["pad"]
    return i * g["pitch"] + g["pad"] + np.arange(int(p["w"]))[None, :]


class CmPlane:
    """``[c, h, w]`` as nb rows a channel, the pad ring zero."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return int(shape[0]) * geometry(plan.params)["nb"]

    def to_rows(self, a: Array, plan: Any) -> Array:
        nb = geometry(plan.params)["nb"]
        a = np.asarray(a, dtype=np.float64)
        flat = np.zeros((a.shape[0], nb * LANES))
        flat[:, pixel_index(plan.params).ravel()] = a.reshape(a.shape[0], -1)
        return flat.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        c, h, w = (int(n) for n in shape)
        flat = np.asarray(r).reshape(c, -1)
        return flat[:, pixel_index(plan.params).ravel()].reshape(c, h, w)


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


def mask_bits(plan: Any) -> bytes:
    """nb + 1 FP32-sized rows: R_MASK slot 0 (bit i = lane i) of each block's
    pixels in the first 16 bytes; row nb = row 0."""
    nb = geometry(plan.params)["nb"]
    flat = np.zeros((nb + 1) * LANES, dtype=bool)
    flat[pixel_index(plan.params).ravel()] = True
    flat[nb * LANES :] = flat[:LANES]
    bits = np.packbits(flat.reshape(nb + 1, LANES), axis=1, bitorder="little")
    rows = np.zeros((nb + 1, 4 * LANES), dtype=np.uint8)
    rows[:, :16] = bits
    return rows.tobytes()


cm_plane = CmPlane()
dw_cm_weights = DwCmWeights()
