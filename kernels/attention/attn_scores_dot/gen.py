"""Case data of the wide-head dot-orientation kernels (attn_scores_dot,
attn_v_dot; attn_v_dot loads this module by path): token-major rows of 128
lanes, a token's head_dim channels in head_dim / 128 consecutive rows."""

from __future__ import annotations

import numpy as np


def _f32(x):
    return np.asarray(x, np.float32).astype(np.float64)


def qk(plan, rng):
    """attn_scores_dot's inputs: q [lq, 512], k [lk, 512]."""
    p = plan.params
    d = p["head_dim"]
    return {
        "q": _f32(rng.uniform(-1.0, 1.0, size=(p["lq"], d))),
        "k": _f32(rng.uniform(-1.0, 1.0, size=(p["lk"], d))),
    }
