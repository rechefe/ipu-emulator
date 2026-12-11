"""dwconv2d_cm's case data, loaded by path (``generator = "gen.py:fan_in"``).

torch's default Conv2d initialisation scale (weight and bias uniform in
+-1/k), x uniform in [-3, 3] (relu6 clips some).
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    c, k = p["channels"], p["k"]
    return {
        "x": rng.uniform(-3.0, 3.0, (c, p["h"], p["w"])).astype(np.float32),
        "wb": rng.uniform(-1.0 / k, 1.0 / k, (c, k * k + 1)).astype(np.float32),
    }
