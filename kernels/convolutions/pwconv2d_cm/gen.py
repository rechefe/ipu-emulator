"""pwconv2d_cm's case data, loaded by path (``generator = "gen.py:fan_in"``).

torch's default Conv2d initialisation scale (weight and bias uniform in
+-1/sqrt(cin)), x uniform in [-3, 3] (relu6 clips some), r in [-1, 1].
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    cin, cout, h, w = p["cin"], p["cout"], p["h"], p["w"]
    bound = 1.0 / np.sqrt(cin)
    out = {
        "x": rng.uniform(-3.0, 3.0, (cin, h, w)).astype(np.float32),
        "wb": rng.uniform(-bound, bound, (cout, cin + 1)).astype(np.float32),
    }
    if p["res"]:
        out["r"] = rng.uniform(-1.0, 1.0, (cout, h, w)).astype(np.float32)
    return out
