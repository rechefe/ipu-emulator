"""maxpool_points' case data, loaded by path (``generator = "gen.py:fn"``)."""

import numpy as np


def negative(plan, rng):
    """Every value in [-2, -1], padding lanes included: a kernel that let a
    padding lane (or a zeroed one) into the max would give 0 or a padding value."""
    shape = (plan.params["channels"], plan.shapes["x"][1])
    return {"x": rng.uniform(-2.0, -1.0, shape).astype(np.float32)}
