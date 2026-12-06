"""dwconv2d_tm_c64's layouts, loaded by path: ``pixels64`` (x, y) and the
weight blocks (``dwconv2d_tm_c64_weights``).

``pixels64`` is conv2d_tm_c64's P64 (``c <= 64``): row ``h * w2 + w // 2``,
lanes ``64 (w % 2) + c``, ``w2 = ceil(w / 2)``. An odd width's pad pixel is
written as ``PAD_JUNK`` here (what an upstream kernel may leave there): the
kernel must never weight it.

``wb`` is the logical tensor ``[C, kh * kw + 1]`` (torch's ``[C, 1, kh, kw]``
weight flattened, the bias last), stored::

    row 0                               lanes c, 64 + c = b[c]
    row 1 + b * kh * kwu + dh * kwu + u lane c      = w[c, dh, u]           (u < kw)
                                        lane 64 + c = w[c, dh, u + 1 - sw]  (0 <= . < kw)
    row 1 + nb * kh * kwu               zero (the last block's prefetch)

``kwu = kw + sw - 1``. Block ``b`` serves the b-th pair of ``e_pairs``; a lane
is zero where its pixel's column ``c0 + u`` (+ 1 for the high half, ``c0 =
2 j sw - pw``) is outside ``[0, w_in)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64
PAD_JUNK = 3.0

Array = Any


class Pixels64:
    """``[h, w, c]``, ``c <= 64``: two pixels a row."""

    def rows(self, shape: tuple[int, ...], plan: Any = None) -> int:
        h, w, _ = (int(n) for n in shape)
        return h * ((w + 1) // 2)

    def to_rows(self, a: Array, plan: Any = None) -> Array:
        a = np.asarray(a, dtype=np.float64)
        h, w, c = a.shape
        out = np.zeros((h, 2 * ((w + 1) // 2), HALF))
        out[:, :w, :c] = a
        if w % 2:
            out[:, w, :] = PAD_JUNK
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        h, w, c = (int(n) for n in shape)
        return np.asarray(r).reshape(h, -1, HALF)[:, :w, :c]


def geometry(p: dict) -> dict:
    """The pair walk the program takes (dwconv2d_tm_c64.asm)."""
    w_in, kw, sw, pw = p["w_in"], p["kw"], p["sw"], p["pw"]
    w_out = (w_in + 2 * pw - kw) // sw + 1
    groups, w2, kwu = (w_out + 1) // 2, (w_in + 1) // 2, kw + sw - 1
    nr = (pw % 2 + kwu) // 2 + 1
    pr0 = -((pw + 1) // 2)
    jr = max(1, min(groups, -(-(w_in + pw - sw - kw + 1) // (2 * sw))))
    e_pairs = sorted({0} | ({1} if pw and groups > 1 else set()) | set(range(jr, groups)))
    pairs = []
    for jj in range(groups):
        pr = jj * sw + pr0
        lo, hi = max(0, -pr), max(0, pr + nr - w2)
        pairs.append({"pr": pr, "lo": lo, "hi": hi, "n": nr - lo - hi, "e": jj in e_pairs})
    return {"groups": groups, "w2": w2, "kwu": kwu, "nr": nr, "e_pairs": e_pairs, "pairs": pairs}


def pack_wb(w: Array, b: Array | None = None) -> Array:
    """``wb [C, kh * kw + 1]`` from torch's ``(w [C, 1, kh, kw], b [C])``."""
    w = np.asarray(w, dtype=np.float64)
    c = w.shape[0]
    bias = np.zeros(c) if b is None else np.asarray(b, dtype=np.float64)
    return np.concatenate([w.reshape(c, -1), bias[:, None]], axis=1)


class DwConv2dTmC64Weights:
    """``wb`` as rows ``[bias | block, dh, u]``, two pixels in the lanes."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        p = plan.params
        g = geometry(p)
        return 2 + len(g["e_pairs"]) * p["kh"] * g["kwu"]

    def to_rows(self, a: Array, plan: Any) -> Array:
        p = plan.params
        kh, kw, sw, pw, w_in = p["kh"], p["kw"], p["sw"], p["pw"], p["w_in"]
        g = geometry(p)
        kwu = g["kwu"]
        a = np.asarray(a, dtype=np.float64)
        c = a.shape[0]
        w = a[:, :-1].reshape(c, kh, kw)
        out = np.zeros((self.rows(a.shape, plan), LANES))
        out[0, :c] = out[0, HALF : HALF + c] = a[:, -1]
        for blk, jj in enumerate(g["e_pairs"]):
            c0 = 2 * jj * sw - pw
            for dh in range(kh):
                for u in range(kwu):
                    row = out[1 + (blk * kh + dh) * kwu + u]
                    if u < kw and 0 <= c0 + u < w_in:
                        row[:c] = w[:, dh, u]
                    t = u + 1 - sw
                    if 0 <= t < kw and 0 <= c0 + u + 1 < w_in:
                        row[HALF : HALF + c] = w[:, dh, t]
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        """Each tap from the first block lane that holds it (0 if none does)."""
        p = plan.params
        kh, kw, sw = p["kh"], p["kw"], p["sw"]
        g = geometry(p)
        kwu, c = g["kwu"], int(shape[0])
        r = np.asarray(r)
        w = np.zeros((c, kh, kw))
        for blk in reversed(range(len(g["e_pairs"]))):
            taps = r[1 + blk * kh * kwu : 1 + (blk + 1) * kh * kwu].reshape(kh, kwu, LANES)
            for dh in range(kh):
                for u in range(kwu):
                    for t, lanes in ((u, slice(0, c)), (u + 1 - sw, slice(HALF, HALF + c))):
                        v = taps[dh, u, lanes]
                        if 0 <= t < kw and np.any(v):
                            w[:, dh, t] = v
        return np.concatenate([w.reshape(c, -1), r[0, :c, None]], axis=1)


pixels64 = Pixels64()
dwconv2d_tm_c64_weights = DwConv2dTmC64Weights()
