"""conv2d_cm_smallcout's stored layouts (``pack = "conv2d_cm_x"`` and
``"conv2d_cm_weights"``), loaded by path.

``x [cin, h, w]``: channel ``c`` is a block of ``ps`` rows (the flattened
plane, 128 elements a row) holding element ``(i, j)`` at ``(i + p) * pitch +
j + p``, zero elsewhere; one zero block follows (the last unit's prefetch).

``wb [cout, cin * k * k + 1]`` (torch's weight flattened, then the bias): one
row a unit ``(o, dh, c)`` at ``(o * k + dh) * cin + c``, ``w[o, c, dh, dw]``
in lane ``(dh * pitch) % 128 + dw`` (the R1 lane the program's R_CYCLIC index
names), the bias in lane 127 of the unit ``(o, 0, 0)``; one zero row follows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128

Array = Any


def geometry(p: Any) -> dict[str, int]:
    """The kernel's derived geometry from its parameters."""
    k, w, h = int(p["k"]), int(p["w"]), int(p["h"])
    pad = (k - 1) // 2
    pitch = w + pad + int(p.get("extra", 0))
    nb = -(-h * pitch // LANES)
    return {"pad": pad, "pitch": pitch, "nb": nb, "ps": nb + (k - 1) * pitch // LANES + 1}


class Conv2dCmX:
    """``x`` as padded, pitch-strided channel blocks (+ one zero block)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return (int(shape[0]) + 1) * geometry(plan.params)["ps"]

    def to_rows(self, a: Array, plan: Any) -> Array:
        g = geometry(plan.params)
        cin, h, w = a.shape
        flat = np.zeros((cin + 1, g["ps"] * LANES))
        pad, pitch = g["pad"], g["pitch"]
        for i in range(h):
            start = (i + pad) * pitch + pad
            flat[:cin, start : start + w] = np.asarray(a, dtype=np.float64)[:, i]
        return flat.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        g = geometry(plan.params)
        cin, h, w = (int(n) for n in shape)
        flat = np.asarray(r).reshape(cin + 1, -1)
        pad, pitch = g["pad"], g["pitch"]
        rows = [flat[:cin, (i + pad) * pitch + pad :][:, :w] for i in range(h)]
        return np.stack(rows, axis=1)


class Conv2dCmWeights:
    """``wb`` as one row a ``(o, dh, c)`` unit (+ one zero row)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        p = plan.params
        return int(shape[0]) * int(p["k"]) * int(p["cin"]) + 1

    def to_rows(self, a: Array, plan: Any) -> Array:
        p = plan.params
        cin, k = int(p["cin"]), int(p["k"])
        pitch = geometry(p)["pitch"]
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        w = a[:, :-1].reshape(cout, cin, k, k)
        out = np.zeros((cout, k, cin, LANES))
        for dh in range(k):
            off = dh * pitch % LANES
            out[:, dh, :, off : off + k] = w[:, :, dh, :]
        out[:, 0, 0, LANES - 1] = a[:, -1]
        return np.concatenate([out.reshape(-1, LANES), np.zeros((1, LANES))])

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        p = plan.params
        cin, k = int(p["cin"]), int(p["k"])
        pitch = geometry(p)["pitch"]
        cout = int(shape[0])
        units = np.asarray(r)[: cout * k * cin].reshape(cout, k, cin, LANES)
        w = np.zeros((cout, cin, k, k))
        for dh in range(k):
            off = dh * pitch % LANES
            w[:, :, dh, :] = units[:, dh, :, off : off + k]
        return np.concatenate([w.reshape(cout, -1), units[:, 0, 0, LANES - 1 :]], axis=1)


conv2d_cm_x = Conv2dCmX()
conv2d_cm_weights = Conv2dCmWeights()
