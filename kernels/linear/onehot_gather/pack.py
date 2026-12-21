"""onehot_gather's constant rows (``[scratch.consts] bytes``)."""

from typing import Any

import numpy as np

LANES = 128


def consts(plan: Any) -> bytes:
    """Per class tile j: 1 - v^2, then 2 v (v = 128 j + lane), FP32; then
    one zero row (the program's last prefetch reads it)."""
    cv = plan.derived["cv"]
    v = np.arange(cv * LANES, dtype=np.float64).reshape(cv, LANES)
    rows = np.stack([1.0 - v * v, 2.0 * v], axis=1).reshape(2 * cv, LANES)
    rows = np.concatenate([rows, np.zeros((1, LANES))])
    return rows.astype("<f4").tobytes()
