"""conv_transpose1d_tm_blocked's case data (conv_transpose1d_tm's), loaded by path (``generator = "gen.py:fn"``).

torch's default ConvTranspose1d initialisation scale (fan-in = cout * 4 for
its weight layout; each output sums 2 taps x cin): weight and bias uniform in
+-1/sqrt(2 * cin), so outputs are O(1) at every width.
"""

import numpy as np


def fan_in(plan, rng):
    cin, cout, t_in = (plan.params[n] for n in ("cin", "cout", "t_in"))
    bound = 1.0 / np.sqrt(2 * cin)
    return {
        "x": rng.uniform(-1.0, 1.0, (t_in, cin)).astype(np.float32),
        "w": rng.uniform(-bound, bound, (cin, cout, 4)).astype(np.float32),
        "b": rng.uniform(-bound, bound, cout).astype(np.float32),
    }
