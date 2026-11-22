"""gqa_attn_v's case data: P a real key softmax, V uniform in [-1, 1).

P[h] is the softmax over the keys (down each column of the key-major
``[lk, lq]`` block) of normal scores, as softmax_columns hands it over: every
column non-negative and summing to 1, so O is a weighted mean of V's keys
(no cancelling sums: the FP32 error stays at the rounding of lk additions).
"""

import numpy as np


def pv(plan, rng):
    p = plan.params
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    s = rng.normal(0.0, 2.0, size=(heads, lk, lq))
    e = np.exp(s - s.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    v = rng.uniform(-1.0, 1.0, size=(kv * d, lk))
    return {
        "p": probs.astype(np.float32).astype(np.float64),
        "v": v.astype(np.float32).astype(np.float64),
    }
