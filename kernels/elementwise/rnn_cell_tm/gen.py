"""Case data for rnn_cell_tm."""


def wide(plan, rng):
    """Gate pre-activations uniform in [-8, 8] (sigmoid / tanh saturate), state in [-1, 1]."""
    p = plan.params
    ht = -(-p["hidden"] // 128)
    ng = 3 if p["dreamer"] else 4
    x = rng.uniform(-8.0, 8.0, size=(p["batch"], ht * 128, ng))
    x[:, p["hidden"] :, :] = 0.0
    gates = x.reshape(p["batch"], ht, 128, ng).transpose(0, 1, 3, 2).reshape(p["batch"], -1)
    state = rng.uniform(-1.0, 1.0, size=(p["batch"], p["hidden"]))
    name = "gates3" if p["dreamer"] else "gates"
    return {name: gates, ("c" if p["lstm"] else "h"): state}
