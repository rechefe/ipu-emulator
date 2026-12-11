"""rmsnorm_rows' constant rows and case data, loaded by path.

``consts`` (a scratch ``bytes`` fill): row 0 = eps * features, row 1 =
sqrt(features), each in all 128 lanes, FP32 (the kernel is FP32-only, so the
bytes are the element values). ``spread``: each token its own scale (0.05 to
4) and offset, so every per-token scalar differs and a wrong lane would show.
"""

import numpy as np


def consts(plan):
    f, eps = plan.params["features"], plan.params["eps"]
    rows = np.empty((2, 128), dtype="<f4")
    rows[0] = np.float32(eps * f)
    rows[1] = np.float32(np.sqrt(f))
    return rows.tobytes()


def spread(plan, rng):
    t, f = plan.params["tokens"], plan.params["features"]
    scale = rng.uniform(0.05, 4.0, (t, 1))
    x = scale * (rng.standard_normal((t, f)) + rng.uniform(-1.0, 1.0, (t, 1)))
    out = {"x": x.astype(np.float32)}
    if plan.params.get("modulate"):
        scale1 = 1.0 + rng.uniform(-0.5, 0.5, f)
        shift = rng.uniform(-0.5, 0.5, f)
        out["ws"] = np.stack((scale1, shift)).astype(np.float32)
    elif plan.params["weight"]:
        out["w"] = rng.uniform(0.5, 1.5, f).astype(np.float32)
    return out
