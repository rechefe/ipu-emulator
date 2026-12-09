"""conv1x1_tm_c64's case data, loaded by path (``generator = "gen.py:fan_in"``).

torch's default Conv2d initialisation scale: weight and bias uniform in
+-1/sqrt(cin), so an output is O(1) at every fan-in.
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    cin, cout = p["cin"], p["cout"]
    bound = 1.0 / np.sqrt(cin)
    w = rng.uniform(-bound, bound, (cout, cin))
    b = rng.uniform(-bound, bound, (cout, 1))
    return {
        "x": rng.uniform(-1.0, 1.0, (p["h_in"], p["w_in"], cin)).astype(np.float32),
        "wb": np.concatenate([w, b], axis=1).astype(np.float32),
    }
