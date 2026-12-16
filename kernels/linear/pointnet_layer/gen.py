"""pointnet_layer's case data, loaded by path (``generator = "gen.py:fn"``).

torch's default Linear initialisation (weight and bias uniform in
+-1/sqrt(cin)), x uniform in [-1, 1] (layer 1: xyz; later layers see the
previous ReLU's output, the chain test covers that), the LayerNorm affine
around its default (gamma 1, beta 0) but not equal to it.
"""

import numpy as np


def fan_in(plan, rng):
    cin, cout, points = (plan.params[n] for n in ("cin", "cout", "points"))
    bound = 1.0 / np.sqrt(cin)
    w = rng.uniform(-bound, bound, (cout, cin))
    b = rng.uniform(-bound, bound, (cout, 1))
    gb = np.stack([rng.uniform(0.5, 1.5, cout), rng.uniform(-0.5, 0.5, cout)])
    return {
        "x": rng.uniform(-1.0, 1.0, (cin, points)).astype(np.float32),
        "wb": np.concatenate([w, b], axis=1).astype(np.float32),
        "gb": gb.astype(np.float32),
    }
