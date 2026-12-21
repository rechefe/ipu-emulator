"""rope_tm's lane masks and case data, loaded by path.

``mask`` (a scratch ``bytes`` fill): R_MASK's eight 128-bit slots, little
endian, bit l = lane l: slot 0 every lane, slot 1 the lanes whose head
position d = l % head_dim is < head_dim / 2, slot 2 the others.

``rope_tables(head_dim, positions)``: the host contract, ``(cos, sin)``
each ``[len(positions), 128]``, lane l = the angle of pair i = (l %
head_dim) % (head_dim / 2): HF's cat(freqs, freqs) tiled across the lanes.
``positions_from_241``: x uniform in [-1, 1) (0 past ``width``), cos / sin
for positions 241.. (SmolVLA's action-expert self-attention), theta 10000.
"""

import numpy as np

THETA = 10000.0
FIRST_POSITION = 241
LANES = 128


def mask(plan):
    d = plan.params["head_dim"]
    lanes = np.arange(LANES)
    lo = sum(1 << int(lane) for lane in lanes[(lanes % d) < d // 2])
    every = (1 << LANES) - 1
    slots = [every, lo, every ^ lo] + [every] * 5
    data = b"".join(s.to_bytes(16, "little") for s in slots)
    return data + bytes(plan.format.row_bytes - len(data))


def rope_tables(head_dim, positions, theta=THETA):
    half = head_dim // 2
    pair = (np.arange(LANES) % head_dim) % half
    inv_freq = theta ** (-2.0 * pair / head_dim)
    angles = positions.astype(np.float64)[:, None] * inv_freq[None, :]
    return np.cos(angles), np.sin(angles)


def positions_from_241(plan, rng):
    p = plan.params
    tokens, width = p["tokens"], p["width"]
    x = rng.uniform(-1.0, 1.0, size=(tokens, width))
    cos, sin = rope_tables(p["head_dim"], np.arange(FIRST_POSITION, FIRST_POSITION + tokens))
    return {
        "x": x.astype(np.float32),
        "cos": cos.astype(np.float32),
        "sin": sin.astype(np.float32),
    }
