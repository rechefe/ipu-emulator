"""gqa_attn_v's case data: P a real key softmax, V uniform in [-1, 1).

P[h] is the softmax over the keys (down each column of the key-major
``[lk, lq]`` block) of normal scores, as softmax_columns hands it over: every
column non-negative and summing to 1, so O is a weighted mean of V's keys
(no cancelling sums: the FP32 error stays at the rounding of lk additions).
The heads are packed as gqa_scores packs them (hpr heads of a KV group side
by side, lane slot m at m * lq); an empty slot of a group's last block holds
a softmax column too (finite, never unpacked).
"""

import numpy as np


def softmax_keys(s):
    e = np.exp(s - s.max(axis=-2, keepdims=True))
    return e / e.sum(axis=-2, keepdims=True)


def pv(plan, rng):
    p = plan.params
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    group = heads // kv
    hpr = max(1, min(group, 128 // lq)) if p["pack_heads"] else 1
    units = -(-group // hpr)
    probs = softmax_keys(rng.normal(0.0, 2.0, size=(kv * units, lk, hpr * lq)))
    v = rng.uniform(-1.0, 1.0, size=(kv * d, lk))
    return {
        "p": probs.astype(np.float32).astype(np.float64),
        "v": v.astype(np.float32).astype(np.float64),
    }
