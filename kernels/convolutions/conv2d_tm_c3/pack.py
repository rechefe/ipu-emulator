"""conv2d_tm_c3's layouts, loaded by path: the pair patches (``c3_pairs``, x),
the weight-load schedule (``c3_weights``, wb) and P64 (``pixels64``, y).

A PAIR is output pixels A = (oh, 2j) and B = (oh, 2j + 1), pair index
P = oh * groups + j. Its union window is kwu = kw + sw columns wide: union
column c is A's tap c (c < kw) and B's tap c - sw (c >= sw). The MULT
order (``slices``) walks, per kernel row dh and input channel ci, each
residue class r of c mod sw from its largest c down: c = 8 6 4 2 0, 7 5 3 1
at 7x7 s2. Slice m multiplies the scalar x[union tap m] by the block pair
(A block, B block) = (w[:, ci, dh, c] or 0, w[:, ci, dh, c - sw] or 0);
slice m's B block is slice m + 1's A block (c - sw is the next c of the
class, and a class ends and starts with a zero block), so the slices are
one CHAIN of 64-lane blocks, slice m at block m: an R_CYCLIC window
sliding 64 elements a MULT. L = kh * cin * kwu slices, one more (all zero)
when that is even.

x  (host im2col over pairs, a pure gather with zero padding): 2N + 1 rows
   (N pairs). Row 2P is Ra lanes 0..127 (R0), row 2P + 1 Ra 128..255 (R1);
   slice m's scalar sits at Ra index o + 1 + m, o = 255 - L (the last slice
   at 255). The last row is zero: the last pair's prefetch reads it.
wb [cout, cin * kh * kw + 1] (torch's weight flattened, the bias last) as
   the 256-row weight-load schedule T: the stream row r is loaded at the
   word whose scalar index is s, from T[s]. Stream row 0 = (b | b), row
   r >= 1 = chain blocks 2r - 2 | 2r - 1. T[o + 2r - 3] = row r (r >= 2),
   T[254] = row 0, T[255] = row 1; other rows zero.
y  P64: row oh * groups + ow // 2, lanes 64 (ow % 2) + o (an odd w_out
   leaves each image row's last upper half a pad pixel).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64
RA = 256

Array = Any


def geometry(p: Any) -> dict[str, int]:
    """The derived values (kernel.toml [derived]) the layouts need."""
    h_out = (p["h_in"] + 2 * p["ph"] - p["kh"]) // p["sh"] + 1
    w_out = (p["w_in"] + 2 * p["pw"] - p["kw"]) // p["sw"] + 1
    groups = (w_out + 1) // 2
    kwu = p["kw"] + p["sw"]
    raw = p["kh"] * p["cin"] * kwu
    slices = raw + 1 - raw % 2
    return {
        "h_out": h_out,
        "w_out": w_out,
        "groups": groups,
        "pairs": h_out * groups,
        "kwu": kwu,
        "L": slices,
        "o": RA - 1 - slices,
    }


def slices(p: Any) -> list[tuple[int, int, int] | None]:
    """(dh, ci, c) per slice in MULT order; None for the padding slice."""
    kwu = p["kw"] + p["sw"]
    out: list[tuple[int, int, int] | None] = []
    for dh in range(p["kh"]):
        for ci in range(p["cin"]):
            for r in range(p["sw"]):
                top = r + ((kwu - 1 - r) // p["sw"]) * p["sw"]
                out += [(dh, ci, c) for c in range(top, -1, -p["sw"])]
    if len(out) % 2 == 0:
        out.append(None)
    return out


class C3Pairs:
    """The image ``[h_in, w_in, cin]`` as each pair's union taps in Ra order."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return 2 * geometry(plan.params)["pairs"] + 1

    def _taps(self, p: Any):
        """Per pair P, per slice m: the image (row, col, channel) or None."""
        g = geometry(p)
        order = slices(p)
        for oh in range(g["h_out"]):
            for j in range(g["groups"]):
                pair = oh * g["groups"] + j
                for m, sl in enumerate(order):
                    if sl is None:
                        continue
                    dh, ci, c = sl
                    ih, iw = oh * p["sh"] - p["ph"] + dh, 2 * j * p["sw"] - p["pw"] + c
                    if 0 <= ih < p["h_in"] and 0 <= iw < p["w_in"]:
                        yield pair, g["o"] + 1 + m, (ih, iw, ci)

    def to_rows(self, a: Array, plan: Any) -> Array:
        a = np.asarray(a, dtype=np.float64)
        out = np.zeros((self.rows(a.shape, plan), LANES))
        flat = out[:-1].reshape(-1, RA)  # pair P's Ra = rows 2P, 2P + 1
        for pair, idx, tap in self._taps(plan.params):
            flat[pair, idx] = a[tap]
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        flat = np.asarray(r)[:-1].reshape(-1, RA)
        img = np.zeros(tuple(int(n) for n in shape))
        for pair, idx, tap in self._taps(plan.params):
            img[tap] = flat[pair, idx]
        return img


class C3Weights:
    """``wb`` as the weight-load schedule T (256 rows)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return RA

    def _chain(self, w: Array, p: Any) -> Array:
        """The L + 1 chain blocks (64 lanes each)."""
        order = slices(p)
        cout = w.shape[0]
        blocks = np.zeros((len(order) + 1, HALF))
        for m, sl in enumerate(order):
            if sl is not None and sl[2] < p["kw"]:
                dh, ci, c = sl
                blocks[m, :cout] = w[:, ci, dh, c]
        # slice m's B block is block m + 1 (the chain's invariant)
        for m, sl in enumerate(order):
            if sl is not None and sl[2] >= p["sw"]:
                dh, ci, c = sl
                assert np.array_equal(blocks[m + 1, :cout], w[:, ci, dh, c - p["sw"]])
        return blocks

    def to_rows(self, a: Array, plan: Any) -> Array:
        p = plan.params
        g = geometry(p)
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        w = a[:, :-1].reshape(cout, p["cin"], p["kh"], p["kw"])
        stream = np.zeros((1 + (g["L"] + 1) // 2, LANES))
        stream[0, :cout] = stream[0, HALF : HALF + cout] = a[:, -1]
        stream[1:] = self._chain(w, p).reshape(-1, LANES)
        out = np.zeros((RA, LANES))
        for r in range(2, len(stream)):
            out[g["o"] + 2 * r - 3] = stream[r]
        out[RA - 2], out[RA - 1] = stream[0], stream[1]
        return out

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        p = plan.params
        g = geometry(p)
        r = np.asarray(r)
        cout = int(shape[0])
        rows = [r[RA - 1]] + [r[g["o"] + 2 * k - 3] for k in range(2, 1 + (g["L"] + 1) // 2)]
        blocks = np.asarray(rows).reshape(-1, HALF)
        w = np.zeros((cout, p["cin"], p["kh"], p["kw"]))
        for m, sl in enumerate(slices(p)):
            if sl is not None and sl[2] < p["kw"]:
                dh, ci, c = sl
                w[:, ci, dh, c] = blocks[m, :cout]
        return np.concatenate([w.reshape(cout, -1), r[RA - 2, :cout, None]], axis=1)


class Pixels64:
    """``[h, w, c]``, c <= 64: two pixels a row (conv2d_tm_c64's P64)."""

    def rows(self, shape: tuple[int, ...], plan: Any = None) -> int:
        h, w, _ = (int(n) for n in shape)
        return h * ((w + 1) // 2)

    def to_rows(self, a: Array, plan: Any = None) -> Array:
        a = np.asarray(a, dtype=np.float64)
        h, w, c = a.shape
        out = np.zeros((h, 2 * ((w + 1) // 2), HALF))
        out[:, :w, :c] = a
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        h, w, c = (int(n) for n in shape)
        return np.asarray(r).reshape(h, -1, HALF)[:, :w, :c]


c3_pairs = C3Pairs()
c3_weights = C3Weights()
pixels64 = Pixels64()
