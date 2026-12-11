"""dwconv2d_tm_c64's case data, loaded by path: torch's default depthwise Conv2d
scale (fan-in kh * kw), weight and bias uniform in +-1/sqrt(kh * kw)."""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    c, kh, kw = p["channels"], p["kh"], p["kw"]
    bound = 1.0 / np.sqrt(kh * kw)
    return {
        "x": rng.uniform(-1.0, 1.0, (p["h_in"], p["w_in"], c)).astype(np.float32),
        "wb": rng.uniform(-bound, bound, (c, kh * kw + 1)).astype(np.float32),
    }
