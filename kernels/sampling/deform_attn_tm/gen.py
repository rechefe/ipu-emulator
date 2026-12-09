"""deform_attn_tm's case data: reference boxes inside the image, offsets that
reach past it (zero padding), softmax'd weights a (head, 12 points) group."""

import numpy as np


def inputs(plan, rng):
    q = plan.params["queries"]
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
    logits = rng.normal(0.0, 1.5, (q, 8, 12))
    e = np.exp(logits - logits.max(-1, keepdims=True))
    attn = (e / e.sum(-1, keepdims=True)).reshape(q, 96)
    v = rng.uniform(-1.0, 1.0, plan.shapes["v"])
    return {
        "off": off.astype(np.float32),
        "ref": ref.astype(np.float32),
        "attn": attn.astype(np.float32),
        "v": v.astype(np.float32),
    }
