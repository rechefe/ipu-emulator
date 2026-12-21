"""The crm cases' data (issue #327), shared by the family.

``small_integers`` fills every input with integers in ``[-4, 4]`` drawn from
``rng``, the case's seeded stream, so a case's data are the same in every
process and nothing is committed. Every such value is exact in E4, so each
row is held unchanged; their products and sums of up to 2048 terms are exact
in FP32, so the outputs do not depend on the order of a sum and the kernels
are compared at EXACT: the golden output is bit-exact.
"""

import numpy as np

#: The largest magnitude drawn.
BOUND = 4


def small_integers(plan, rng):
    """Every input of the case: integers in ``[-BOUND, BOUND]``."""
    return {
        name: rng.integers(-BOUND, BOUND + 1, size=plan.shapes[name]).astype(np.float64)
        for name, tensor in plan.manifest.tensors.items()
        if tensor.role == "input" and name in plan.shapes
    }
