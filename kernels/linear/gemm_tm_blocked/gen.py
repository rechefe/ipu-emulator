"""gemm_tm_blocked's case data, loaded by path (``generator = "gen.py:fan_in"``):
torch's default Linear initialisation scale, weight and bias uniform in
+-1/sqrt(in); x in [-2, 2], a residual in [-1, 1] (as gemm_tm's)."""

import numpy as np


def fan_in(plan, rng):
    p = plan.params
    inp, out, rows = p["in_features"], p["out_features"], p["batch"] * p["tokens"]
    bound = 1.0 / np.sqrt(inp)
    data = {
        "x": rng.uniform(-2.0, 2.0, (rows, inp)).astype(np.float32),
        "w": rng.uniform(-bound, bound, (out, inp)).astype(np.float32),
    }
    if p["has_bias"]:
        data["b"] = rng.uniform(-bound, bound, out).astype(np.float32)
    if p["has_residual"]:
        data["r"] = rng.uniform(-1.0, 1.0, (rows, out)).astype(np.float32)
    return data
