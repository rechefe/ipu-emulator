"""conv2d_tm_c3's case data, loaded by path (``generator = "gen.py:fan_in"``).

torch's default Conv2d initialisation scale: weight and bias uniform in
+-1/sqrt(cin * kh * kw), so an output is O(1) at every fan-in (as in a trained
network); the image is uniform in [-1, 1].
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    cin, cout, kh, kw = p["cin"], p["cout"], p["kh"], p["kw"]
    bound = 1.0 / np.sqrt(cin * kh * kw)
    w = rng.uniform(-bound, bound, (cout, cin * kh * kw))
    b = rng.uniform(-bound, bound, (cout, 1))
    return {
        "x": rng.uniform(-1.0, 1.0, (p["h_in"], p["w_in"], cin)).astype(np.float32),
        "wb": np.concatenate([w, b], axis=1).astype(np.float32),
    }
