"""layernorm_rows' case data, loaded by path (``generator = "gen.py:fn"``).

``offset``: each sample has its own mean (up to +-4) and spread (0.25 to 2),
so the mean is several standard deviations off zero, where an E[x^2] - mu^2
variance would cancel: the two-pass variance is what keeps the result at
the FP32 tolerance. ``constant``: every feature of a sample equal (var = 0,
y = beta), at values the FP32 mean holds exactly.
"""

import numpy as np


def _affine(plan, rng):
    f = plan.params["features"]
    return {
        "gamma": rng.uniform(0.5, 1.5, f).astype(np.float32),
        "beta": rng.uniform(-0.5, 0.5, f).astype(np.float32),
    }


def offset(plan, rng):
    batch, f = plan.params["batch"], plan.params["features"]
    mean = rng.uniform(-4.0, 4.0, (batch, 1))
    std = rng.uniform(0.25, 2.0, (batch, 1))
    x = mean + std * rng.standard_normal((batch, f))
    return {"x": x.astype(np.float32), **_affine(plan, rng)}


def constant(plan, rng):
    batch, f = plan.params["batch"], plan.params["features"]
    values = rng.choice([-2.0, -0.5, 0.75, 3.0], (batch, 1))
    return {"x": np.repeat(values, f, axis=1).astype(np.float32), **_affine(plan, rng)}
