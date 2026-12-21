"""conv2d_cm_s2's case data, loaded by path (``generator = "gen.py:fan_in"``).

torch's default Conv2d initialisation scale (weight and bias uniform in
+-1/sqrt(9 cin)), x uniform in [-1, 1].
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    cin, cout = p["cin"], p["cout"]
    bound = 1.0 / np.sqrt(9 * cin)
    return {
        "x": rng.uniform(-1.0, 1.0, (cin, 2 * p["ho"], 2 * p["wo"])).astype(np.float32),
        "wb": rng.uniform(-bound, bound, (cout, 9 * cin + 1)).astype(np.float32),
    }
