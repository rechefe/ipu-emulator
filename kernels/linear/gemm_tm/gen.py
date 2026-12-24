"""gemm_tm's case data, loaded by path (``generator = "gen.py:fn"``).

torch's default Linear initialisation scale: weight and bias uniform in
+-1/sqrt(in), so a pre-activation is O(1) at every fan-in (as in a trained
model) and lands on both sides of silu's / gelu's / relu's knee. a spans
[-2, 2]; a residual is uniform [-1, 1].
"""

import numpy as np

LANES = 128


def _common(plan, rng, inp):
    p = plan.params
    out, tokens = p["out_features"], p["batch"] * p["tokens"]
    bound = 1.0 / np.sqrt(inp)
    data = {"w": rng.uniform(-bound, bound, (out, inp)).astype(np.float32)}
    if p["has_bias"]:
        data["b"] = rng.uniform(-bound, bound, out).astype(np.float32)
    if p["has_residual"]:
        data["rs" if p["pitched"] else "r"] = rng.uniform(-1.0, 1.0, (tokens, out)).astype(
            np.float32
        )
    return data


def fan_in(plan, rng):
    p = plan.params
    data = _common(plan, rng, p["in_features"])
    data["x"] = rng.uniform(-2.0, 2.0, (p["batch"] * p["tokens"], p["in_features"])).astype(
        np.float32
    )
    return data


def gated(plan, rng):
    """g and u in gemm_tm's gu layout (tiles alternating), zero past in in
    both; g spans [-4, 4] (silu's curve), u [-2, 2]."""
    p = plan.params
    inp, tokens = p["in_features"], p["batch"] * p["tokens"]
    data = _common(plan, rng, inp)
    ct = -(-inp // LANES)
    gu = np.zeros((tokens, ct, 2, LANES), dtype=np.float32)
    g = np.zeros((tokens, ct * LANES), dtype=np.float32)
    u = np.zeros((tokens, ct * LANES), dtype=np.float32)
    g[:, :inp] = rng.uniform(-4.0, 4.0, (tokens, inp))
    u[:, :inp] = rng.uniform(-2.0, 2.0, (tokens, inp))
    gu[:, :, 0] = g.reshape(tokens, ct, LANES)
    gu[:, :, 1] = u.reshape(tokens, ct, LANES)
    data["gu"] = gu.reshape(tokens, 2 * ct * LANES)
    return data


def seeded(plan, rng):
    """``gated`` or ``fan_in``, as the case is gated or not (a sweep over both)."""
    return (gated if plan.params["gated"] else fan_in)(plan, rng)
