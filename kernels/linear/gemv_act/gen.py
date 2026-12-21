"""gemv_act's case data, loaded by path (``generator = "gen.py:fn"``).

torch's default Linear initialisation scale: weight and bias uniform in
+-1/sqrt(in), so a pre-activation is O(1) at every fan-in (as in a trained
model) and lands on both sides of relu's and mish's knee. x spans [-3, 3]
so act_in = mish sees its curved range (mish(-3) = -0.15, mish(3) = 2.99).
"""

import numpy as np


def fan_in(plan, rng):
    batch, inp, out = (plan.params[n] for n in ("batch", "in_features", "out_features"))
    bound = 1.0 / np.sqrt(inp)
    return {
        "x": rng.uniform(-3.0, 3.0, (batch, inp)).astype(np.float32),
        "w": rng.uniform(-bound, bound, (out, inp)).astype(np.float32),
        "b": rng.uniform(-bound, bound, out).astype(np.float32),
    }


#: concat's linears: their output widths (a multiple of 128 each, summing to
#: the case's out_features), as DP3's cond encoders 2C = 1024 / 2048 / 4096.
CONCAT_OUTS = (128, 256, 384)


def concat(plan, rng):
    """Three fan_in linears on one x, concatenated by ``pack.concat_linears``
    (loaded by path, as the harness loads this file)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "gemv_act_pack", Path(__file__).with_name("pack.py")
    )
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    inp = plan.params["in_features"]
    bound = 1.0 / np.sqrt(inp)
    ws = [rng.uniform(-bound, bound, (o, inp)).astype(np.float32) for o in CONCAT_OUTS]
    bs = [rng.uniform(-bound, bound, o).astype(np.float32) for o in CONCAT_OUTS]
    w, b, _ = pack.concat_linears(ws, bs)
    x = rng.uniform(-3.0, 3.0, (plan.params["batch"], inp)).astype(np.float32)
    return {"x": x, "w": w, "b": b}
