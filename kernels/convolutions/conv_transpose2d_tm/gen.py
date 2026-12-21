"""conv_transpose2d_tm's case data, loaded by path (``generator = "gen.py:fan_in"``).

Each output sums cin products (one tap): weight and bias uniform in
+-1/sqrt(cin), so outputs are O(1) at every width.
"""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    cin, cout, k = p["cin"], p["cout"], p["k"]
    bound = 1.0 / np.sqrt(cin)
    return {
        "x": rng.uniform(-1.0, 1.0, (p["h_in"], p["w_in"], cin)).astype(np.float32),
        "w": rng.uniform(-bound, bound, (cin, cout, k, k)).astype(np.float32),
        "b": rng.uniform(-bound, bound, cout).astype(np.float32),
    }
