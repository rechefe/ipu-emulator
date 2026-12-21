"""Case data and the R_MASK images of the windowed attention kernels
(attn_scores_win, attn_v_win; attn_v_win loads this module by path).

Layouts (rows of 128 lanes, D = head_dim, ct = ceil(heads D / 128)):
q ``[lq, 128 ct]`` (lq = windows nq queries), k / v ``[lk, 128 ct]`` (lk =
windows n keys) token-major, window-major (query w nq + i, key w n + j),
heads at stride D, zero past heads D. nq = n, or n / 4 (q_stride 2).
"""

from __future__ import annotations

import numpy as np

LANES = 128


def _f32(x):
    return np.asarray(x, np.float32).astype(np.float64)


def tm_rows(x: np.ndarray, ct: int) -> np.ndarray:
    out = np.zeros((x.shape[0], LANES * ct))
    out[:, : x.shape[1]] = x
    return out


def _slot(lo: int, hi: int) -> bytes:
    bits = np.zeros(LANES, np.uint8)
    bits[lo:hi] = 1
    return np.packbits(bits, bitorder="little").tobytes()


def _image(slots) -> bytes:
    """One R_MASK image (8 slots of 16 bytes, bit i = lane i) in a 512-byte row."""
    body = b"".join(_slot(lo, hi) for lo, hi in slots)
    return body.ljust(8 * 16, b"\x00").ljust(4 * LANES, b"\x00")


def head_masks(plan) -> bytes:
    """Row h: slot 0 head h's lanes in its first tile, slot 1 in the next
    (a head straddling two tiles), the rest 0 (slot 7: the zero mask)."""
    d = plan.params["head_dim"]
    rows = []
    for h in range(plan.params["heads"]):
        off = d * h % LANES
        rows.append(_image([(off, min(off + d, LANES)), (0, max(0, off + d - LANES))]))
    return b"".join(rows)


def tile_masks(plan) -> bytes:
    """Row t: slot 0 the lanes of the first head in tile t, slot 1 of the
    second (head_dim >= 64: at most two), past heads D none; slot 2 every
    lane (attn_v_win's rv pass)."""
    heads, d = plan.params["heads"], plan.params["head_dim"]
    ct = -(-heads * d // LANES)
    rows = []
    for t in range(ct):
        lo, hi = LANES * t, min(LANES * (t + 1), heads * d)
        ha = lo // d
        cut = min(d * (ha + 1), hi)
        rows.append(_image([(0, cut - lo), (cut - lo, hi - lo), (0, LANES)]))
    return b"".join(rows)


def qk(plan, rng):
    """attn_scores_win's inputs: q, k token-major in window order."""
    p, d = plan.params, plan.derived
    hd = p["heads"] * p["head_dim"]
    q = rng.uniform(-1.0, 1.0, size=(d["lq"], hd))
    k = rng.uniform(-1.0, 1.0, size=(d["lk"], hd))
    return {"q": _f32(tm_rows(q, d["ct"])), "k": _f32(tm_rows(k, d["ct"]))}


def pv(plan, rng):
    """attn_v_win's inputs: numerators e in (0, 1] in attn_softmax_tm's rows
    (lanes past n 0, phantom row 0), their reciprocal sums rv, v token-major."""
    p, d = plan.params, plan.derived
    heads, n, lq, np2 = p["heads"], p["win"], d["lq"], 2 * d["np"]
    e = np.zeros((heads, np2, LANES))
    e[:, :lq, :n] = _f32(rng.uniform(0.01, 1.0, size=(heads, lq, n)))
    rv = np.zeros((heads, d["nbh"] * LANES))
    rv[:, :lq] = _f32(1.0 / e[:, :lq].sum(axis=-1))
    v = rng.uniform(-1.0, 1.0, size=(d["lk"], heads * p["head_dim"]))
    return {"e": e.reshape(-1, LANES), "rv": rv.reshape(-1, LANES), "v": _f32(tm_rows(v, d["ct"]))}
