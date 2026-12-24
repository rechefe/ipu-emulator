"""splice_lanes' constant rows."""

import numpy as np


def masks(plan):
    """1.0 before lane ``take % 128`` and 0 from it on, then the opposite (FP32)."""
    left = np.arange(128) < plan.params["take"] % 128
    return np.stack([left, ~left]).astype("<f4").tobytes()
