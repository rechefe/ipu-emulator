"""Case data for swiglu_gate."""


def wide(plan, rng):
    """g uniform in [-30, 30] (silu saturates: ~0 below, ~g above), u in [-4, 4]."""
    shape = (plan.params["channels"], plan.params["tokens"])
    return {
        "g": rng.uniform(-30.0, 30.0, size=shape),
        "u": rng.uniform(-4.0, 4.0, size=shape),
    }
