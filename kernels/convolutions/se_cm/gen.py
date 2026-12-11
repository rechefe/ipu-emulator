"""se_cm's case data, loaded by path (``generator = "gen.py:data"``):
x uniform in [-1, 1] plus a per-channel offset (pool), z in [-4, 4] and wb
at pwconv2d_cm's fan-in scale (fold)."""

import numpy as np


def data(plan, rng):
    p = plan.params
    c = p["channels"]
    if p["fold"]:
        bound = 1.0 / np.sqrt(c)
        return {
            "z": rng.uniform(-4.0, 4.0, c).astype(np.float32),
            "wb": rng.uniform(-bound, bound, (p["cout"], c + 1)).astype(np.float32),
        }
    x = rng.uniform(-1.0, 1.0, (c, p["h"], p["w"])) + rng.uniform(-2.0, 2.0, (c, 1, 1))
    return {"x": x.astype(np.float32)}
