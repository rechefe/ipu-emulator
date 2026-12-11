"""onehot_gather's case data, loaded by path (``generator = "gen.py:fn"``):
integer-valued float indices in [0, classes), the first and the last class
always among them."""

import numpy as np


def indices(plan, rng):
    p = plan.params
    n, v = p["tokens"], p["classes"]
    idx = rng.integers(0, v, n).astype(np.float32)
    idx[0] = v - 1
    if n > 1:
        idx[-1] = 0
    return {"idx": idx}


def out_of_range(plan, rng):
    """Some indices past the classes or negative: their rows are all zero."""
    data = indices(plan, rng)
    data["idx"][1::3] = plan.params["classes"]
    data["idx"][2::3] = -1.0
    return data
