"""attn_merge_tm's case data: per chunk an attention output o_c (as attn_v
writes it) and the softmax statistics of its rows in attn_softmax_tm's
layout (row h nbh + i // 128, lane i % 128; 0 past the head's queries):
maxv_c ~ N(0, spread) and rv_c = 1 / l_c, l_c in [1, 8192]."""

from __future__ import annotations

import numpy as np

LANES = 128


def _cdiv(a, b):
    return -(-a // b)


def _f32(x):
    return np.asarray(x, dtype=np.float32)


def stat_rows(x: np.ndarray, lq: int) -> np.ndarray:
    """[chunks, heads, lq] -> stats rows [chunks * heads * nbh, 128], 0 past lq."""
    c, heads, _ = x.shape
    nbh = _cdiv(_cdiv(lq, 2), 64)
    out = np.zeros((c, heads, nbh * LANES), np.float32)
    out[..., :lq] = x
    return out.reshape(c * heads * nbh, LANES)


def stats(plan, rng):
    p = plan.params
    c, heads, d, lq = p["chunks"], p["heads"], p["head_dim"], p["lq"]
    o = rng.uniform(-1.0, 1.0, size=(c * lq, heads * d))
    m = rng.normal(0.0, p["spread"], size=(c, heads, lq))
    l_sum = rng.uniform(1.0, 8192.0, size=(c, heads, lq))
    return {"oc": _f32(o), "mc": stat_rows(m, lq), "rc": stat_rows(1.0 / l_sum, lq)}
