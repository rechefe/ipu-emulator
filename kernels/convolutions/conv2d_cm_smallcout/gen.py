"""conv2d_cm_smallcout's case data, loaded by path (``generator = "gen.py:fan_in"``).

torch's default Conv2d initialisation scale (weight and bias uniform in
+-1/sqrt(cin * k * k)), x and y_in uniform in [-1, 1].
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    cin, cout, k = p["cin"], p["cout"], p["k"]
    bound = 1.0 / np.sqrt(cin * k * k)
    out = {
        "x": rng.uniform(-1.0, 1.0, (cin, p["h"], p["w"])).astype(np.float32),
        "wb": rng.uniform(-bound, bound, (cout, cin * k * k + 1)).astype(np.float32),
    }
    if p["acc"]:
        out["y_in"] = rng.uniform(-1.0, 1.0, (cout, plan.derived["nb"] * 128)).astype(np.float32)
    return out
