"""pwconv2d_cm's stored layouts (``pack = "cm_plane"`` and ``"cm_pw_weights"``)
and its mask scratch (``bytes = "pack.py:mask_bytes"``), loaded by path.

``cm_plane [c, h, w]``: channel ``c`` is a block of ``nb`` rows (the flattened
plane, 128 elements a row) holding pixel ``(i, j)`` at ``(i + pad) * pitch +
pad + j``, ``pitch = w + pad``, zero elsewhere (the pad ring).

``cm_pw_weights [cout, cin + 1]`` (torch's weight, then the bias): two rows an
output channel, element ``c`` = ``w[o, c]``, element ``cin`` = ``b[o]``; one
zero row follows (the last channel's weight prefetch).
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


class CmPwWeights:
    """``wb`` as two rows an output channel (+ one zero row)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return 2 * int(shape[0]) + 1

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        out = np.zeros((2 * a.shape[0] + 1, LANES))
        out[: 2 * a.shape[0]].reshape(a.shape[0], 2 * LANES)[:, : a.shape[1]] = a
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cout, n = (int(s) for s in shape)
        return np.asarray(r)[: 2 * cout].reshape(cout, 2 * LANES)[:, :n]


def mask_bytes(plan: Any) -> bytes:
    """nb + 1 FP32 rows: 1.0 at the plane's pixels, 0 elsewhere; row nb = row 0."""
    nb = geometry(plan.params)["nb"]
    flat = np.zeros((nb + 1) * LANES, dtype=np.float32)
    flat[pixel_index(plan.params).ravel()] = 1.0
    flat[nb * LANES :] = flat[:LANES]
    return flat.tobytes()


cm_plane = CmPlane()
cm_pw_weights = CmPwWeights()
