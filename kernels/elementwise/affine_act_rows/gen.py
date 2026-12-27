"""affine_act_rows' case data, loaded by path: values an activation is not
nearly linear at (``wide``), positive ones (``positive``, for reciprocal and
rsqrt), and ones far out in both tails (``saturated``)."""

import numpy as np


def _drawn(plan, rng, x, s, c):
    p = plan.params
    rows, features = p["batch"] * p["tokens"], p["features"]
    data = {
        "x": rng.uniform(*x, size=(rows, features)),
        "s": rng.uniform(*s, size=(p["batch"], features)),
    }
    if p["shift"]:
        data["c"] = rng.uniform(*c, size=(p["batch"], features))
    return {name: a.astype(np.float32).astype(np.float64) for name, a in data.items()}


def wide(plan, rng):
    return _drawn(plan, rng, (-4.0, 4.0), (0.5, 2.0), (-2.0, 2.0))


def positive(plan, rng):
    return _drawn(plan, rng, (0.1, 4.0), (0.5, 2.0), (0.1, 2.0))


def saturated(plan, rng):
    return _drawn(plan, rng, (-200.0, 200.0), (0.5, 2.0), (-2.0, 2.0))
