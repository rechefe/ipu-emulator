"""conv1d_tm_blocked's case data (conv1d_tm's), loaded by path (``generator = "gen.py:fn"``).

torch's default Conv1d initialisation scale: weight and bias uniform in
+-1/sqrt(cin * k), so an output is O(1) at every fan-in (as in a trained
UNet) and the FP32 accumulation error stays comparable across shapes.
"""

import numpy as np


def fan_in(plan, rng):
    cin, cout, t_in, k = (plan.params[n] for n in ("cin", "cout", "t_in", "k"))
    bound = 1.0 / np.sqrt(cin * k)
    return {
        "x": rng.uniform(-1.0, 1.0, (t_in, cin)).astype(np.float32),
        "w": rng.uniform(-bound, bound, (cout, cin, k)).astype(np.float32),
        "b": rng.uniform(-bound, bound, cout).astype(np.float32),
    }
