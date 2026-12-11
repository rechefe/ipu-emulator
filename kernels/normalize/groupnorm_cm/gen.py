"""groupnorm_cm's case data, loaded by path (``generator = "gen.py:data"``).

x is uniform in [-1, 1] plus a per-group offset (so the mean matters),
gamma in [0.5, 1.5], beta in [-0.5, 0.5].
"""

import numpy as np


def data(plan, rng):
    p = plan.params
    c, g = p["channels"], p["groups"]
    x = rng.uniform(-1.0, 1.0, (c, p["h"], p["w"]))
    x += np.repeat(rng.uniform(-2.0, 2.0, g), c // g)[:, None, None]
    return {
        "x": x.astype(np.float32),
        "gamma": rng.uniform(0.5, 1.5, c).astype(np.float32),
        "beta": rng.uniform(-0.5, 0.5, c).astype(np.float32),
    }
