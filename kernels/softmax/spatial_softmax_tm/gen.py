"""spatial_softmax_tm's case data: random logits and robomimic's keypoint grid.

``pos`` is robomimic's ``np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1,
1, H))`` flattened row-major (pixel ``p = h * W + w``): row 0 x, row 1 y.
"""

import numpy as np


def grid(h, w):
    px, py = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
    return np.stack([px.reshape(-1), py.reshape(-1)]).astype(np.float32)


def keypoints(plan, rng):
    h, w, c = (plan.params[k] for k in ("H", "W", "channels"))
    x = plan.params["spread"] * rng.standard_normal((h * w, c))
    return {"x": x.astype(np.float32), "pos": grid(h, w)}
