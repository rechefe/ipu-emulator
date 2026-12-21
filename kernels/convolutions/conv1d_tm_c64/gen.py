"""conv1d_tm_c64's case data and its R_MASK image, loaded by path.

``fan_in``: torch's default Conv1d initialisation scale (weight and bias
uniform in +-1/sqrt(cin * k)), as conv1d_tm's generator.
"""

import numpy as np

#: R_MASK image: slot 1 lanes 0..63, every other slot every lane (16 bytes a
#: slot, bit i = lane i).
MASK_SLOTS = (b"\xff" * 16, b"\xff" * 8 + b"\x00" * 8) + (b"\xff" * 16,) * 6


def lane_masks(plan):
    """The ``lanes`` scratch row: the eight R_MASK slots, then zeros."""
    return b"".join(MASK_SLOTS).ljust(512, b"\x00")


def fan_in(plan, rng):
    cin, cout, t_in, k = (plan.params[n] for n in ("cin", "cout", "t_in", "k"))
    bound = 1.0 / np.sqrt(cin * k)
    return {
        "x": rng.uniform(-1.0, 1.0, (t_in, cin)).astype(np.float32),
        "w": rng.uniform(-bound, bound, (cout, cin, k)).astype(np.float32),
        "b": rng.uniform(-bound, bound, cout).astype(np.float32),
    }
