"""rmsnorm_heads_tm's constant rows, lane masks and case data, loaded by path.

``consts``: row 0 = eps * 64, row 1 = 8 = sqrt(64), FP32 in every lane.
``mask``: R_MASK slots, bit l = lane l: slot 0 every lane, slot 1 lanes
0..63 (a row's first head), slot 2 lanes 64..127 (its second).
``spread``: per (token, head) its own scale (0.05 to 4) and offset.
"""

import numpy as np


def consts(plan):
    rows = np.empty((2, 128), dtype="<f4")
    rows[0] = np.float32(plan.params["eps"] * 64)
    rows[1] = np.float32(8.0)
    return rows.tobytes()


def mask(plan):
    every, lo = (1 << 128) - 1, (1 << 64) - 1
    slots = [every, lo, every ^ lo] + [every] * 5
    data = b"".join(s.to_bytes(16, "little") for s in slots)
    return data + bytes(plan.format.row_bytes - len(data))


def spread(plan, rng):
    t, h = plan.params["tokens"], plan.params["heads"]
    scale = rng.uniform(0.05, 4.0, (t, h, 1))
    x = scale * (rng.standard_normal((t, h, 64)) + rng.uniform(-1.0, 1.0, (t, h, 1)))
    return {
        "x": x.reshape(t, h * 64).astype(np.float32),
        "w": rng.uniform(0.5, 1.5, 64).astype(np.float32),
    }
