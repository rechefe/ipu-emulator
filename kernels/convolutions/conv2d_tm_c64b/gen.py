"""conv2d_tm_c64b's case data and its R_MASK image, loaded by path.

``fan_in``: torch's default Conv2d initialisation scale (weight and bias
uniform in +-1/sqrt(cin * 9)), x and the residual uniform in [-1, 1], as
conv2d_tm_c64's generator.
"""

import numpy as np

#: R_MASK image: slot 0 every lane, slot 1 lanes 0..63, slot 2 lanes 64..127,
#: the rest every lane (16 bytes a slot, bit i = lane i).
MASK_SLOTS = (b"\xff" * 16, b"\xff" * 8 + b"\x00" * 8, b"\x00" * 8 + b"\xff" * 8) + (
    b"\xff" * 16,
) * 5


def lane_masks(plan):
    """The ``lanes`` scratch row: the eight R_MASK slots, then zeros."""
    return b"".join(MASK_SLOTS).ljust(512, b"\x00")


def fan_in(plan, rng):
    p = plan.params
    cin, cout = p["cin"], p["cout"]
    bound = 1.0 / np.sqrt(cin * 9)
    w = rng.uniform(-bound, bound, (cout, cin * 9))
    b = rng.uniform(-bound, bound, (cout, 1))
    out = {
        "x": rng.uniform(-1.0, 1.0, (p["h_in"], p["w_in"], cin)).astype(np.float32),
        "wb": np.concatenate([w, b], axis=1).astype(np.float32),
    }
    if p["residual"]:
        out["r"] = rng.uniform(-1.0, 1.0, (p["h_in"], p["w_in"], cout)).astype(np.float32)
    return out
