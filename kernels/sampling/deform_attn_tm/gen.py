"""deform_attn_tm's case data: reference boxes / points inside the image,
offsets that reach past it (zero padding), softmax'd weights a (head,
levels x points) group."""

import numpy as np


def inputs(plan, rng):
    p = plan.params
    q = p["queries"]
    group = p.get("levels", 3) * p.get("points", 4)
    if p.get("ref_groups", 0):
        ref = rng.uniform(0.05, 0.95, plan.shapes["ref"])
        off = rng.uniform(-4.0, 4.0, plan.shapes["off"])
    else:
        ref = np.stack(
            [
                rng.uniform(0.05, 0.95, q),
                rng.uniform(0.05, 0.95, q),
                rng.uniform(0.05, 1.0, q),
                rng.uniform(0.05, 1.0, q),
            ],
            axis=1,
        )
        off = rng.uniform(-6.0, 6.0, plan.shapes["off"])
    logits = rng.normal(0.0, 1.5, (q, 8, group))
    e = np.exp(logits - logits.max(-1, keepdims=True))
    attn = (e / e.sum(-1, keepdims=True)).reshape(q, 8 * group)
    v = rng.uniform(-1.0, 1.0, plan.shapes["v"])
    return {
        "off": off.astype(np.float32),
        "ref": ref.astype(np.float32),
        "attn": attn.astype(np.float32),
        "v": v.astype(np.float32),
    }
