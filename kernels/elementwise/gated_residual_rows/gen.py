"""gated_residual_rows' case data, loaded by path: ``ones_gate`` is a plain
residual add (ResNet's basic-block exit, act = relu): y and r uniform in
[-1, 1), gate 1 in every lane."""

import numpy as np


def ones_gate(plan, rng):
    tokens, features = plan.params["tokens"], plan.params["features"]
    y, r = (rng.uniform(-1.0, 1.0, size=(tokens, features)) for _ in range(2))
    return {
        "y": y.astype(np.float32).astype(np.float64),
        "r": r.astype(np.float32).astype(np.float64),
        "gate": np.ones(features),
    }
