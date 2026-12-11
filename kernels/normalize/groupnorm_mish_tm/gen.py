"""groupnorm_mish_tm's case data: groups with their own mean and spread.

Loaded by path (``generator = "gen.py:fn"``). Each function takes the case's
plan and its seeded generator and returns every input (``scale`` and ``bias``
too: the kernel ignores them without ``film``). x is time-major, ``[T, channels]``.
"""

import numpy as np


def _affine(plan, rng):
    channels = plan.params["channels"]
    return {
        "gamma": rng.uniform(0.5, 1.5, channels).astype(np.float32),
        "beta": rng.uniform(-0.5, 0.5, channels).astype(np.float32),
        "scale": rng.uniform(-1.5, 1.5, channels).astype(np.float32),
        "bias": rng.uniform(-0.5, 0.5, channels).astype(np.float32),
    }


def offset_groups(plan, rng):
    """x normal per group, each group with its own mean (-2..2) and std
    (0.25..2): a kernel that mixes groups, or loses the mean, fails."""
    channels, steps, groups = (plan.params[k] for k in ("channels", "T", "groups"))
    cpg = channels // groups
    mean = np.repeat(rng.uniform(-2.0, 2.0, groups), cpg)[None, :]
    std = np.repeat(rng.uniform(0.25, 2.0, groups), cpg)[None, :]
    x = mean + std * rng.standard_normal((steps, channels))
    return {"x": x.astype(np.float32), **_affine(plan, rng)}


def constant_groups(plan, rng):
    """x constant over each group: variance 0, so inv = rsqrt(eps) and z = beta."""
    channels, steps, groups = (plan.params[k] for k in ("channels", "T", "groups"))
    level = np.repeat(rng.uniform(-2.0, 2.0, groups), channels // groups)
    x = np.broadcast_to(level[None, :], (steps, channels))
    return {"x": x.astype(np.float32), **_affine(plan, rng)}
