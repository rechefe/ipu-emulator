"""rope's case data: x uniform in [-1, 1), cos/sin gathered from real positions.

The host contract (rope.asm): ``cos[i, t] = cos(pos[t] * theta ** (-2 i / head_dim))``
and ``sin`` likewise, for ``i < head_dim / 2``, already gathered for this call's
position ids. The generator uses consecutive positions starting at
``FIRST_POSITION`` (SmolVLA's action-expert self-attention: positions 241..),
theta 10000.
"""

import numpy as np

THETA = 10000.0
FIRST_POSITION = 241


def rope_tables(head_dim: int, positions: np.ndarray, theta: float = THETA):
    """``(cos, sin)``, each ``[head_dim / 2, len(positions)]`` in float64."""
    half = head_dim // 2
    inv_freq = theta ** (-2.0 * np.arange(half, dtype=np.float64) / head_dim)
    angles = inv_freq[:, None] * positions.astype(np.float64)[None, :]
    return np.cos(angles), np.sin(angles)


def positions_from_241(plan, rng):
    p = plan.params
    heads, head_dim, tokens = p["heads"], p["head_dim"], p["tokens"]
    x = rng.uniform(-1.0, 1.0, size=(heads * head_dim, tokens))
    positions = np.arange(FIRST_POSITION, FIRST_POSITION + tokens)
    cos, sin = rope_tables(head_dim, positions)
    return {
        "x": x.astype(np.float32).astype(np.float64),
        "cos": cos.astype(np.float32).astype(np.float64),
        "sin": sin.astype(np.float32).astype(np.float64),
    }
