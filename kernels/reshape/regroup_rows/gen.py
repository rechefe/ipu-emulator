"""regroup_rows' constants."""

import numpy as np


def windows(plan):
    """Row 0: zeros; row 1 + s: 1.0 in slot s's lanes, 0 elsewhere (FP32)."""
    slots, width = plan.params["slots"], plan.params["width"]
    slot = np.arange(128) // width
    return (slot == np.arange(-1, slots)[:, None]).astype("<f4").tobytes()
