from collections.abc import Mapping

import torch
import torch.nn.functional as F

LANES = 128

#: act_out by its code: 0 none, 1 silu, 2 gelu_tanh, 3 relu, 4 gelu, 5 relu6, 6 elu (alpha 1), 7 tanh.
ACTS = {
    0: lambda v: v,
    1: F.silu,
    2: lambda v: F.gelu(v, approximate="tanh"),
    3: F.relu,
    4: F.gelu,
    5: F.relu6,
    6: F.elu,
    7: torch.tanh,
}

#: gate_act by its code: 0 silu (SwiGLU), 1 gelu_tanh (GeGLU, Gemma), 2 gelu (erf), 3 relu.
GATES = {0: F.silu, 1: ACTS[2], 2: F.gelu, 3: F.relu}


def gated_input(gu: torch.Tensor, in_features: int, gate_act: int = 0) -> torch.Tensor:
    """``gate(g) * u`` from gemm_tm's ``gu`` layout: per token the 128-lane
    tiles of g and u alternate (``pack.concat_gate_up``)."""
    ct = -(-in_features // LANES)
    tiles = gu.reshape(gu.shape[0], ct, 2, LANES)
    g = tiles[:, :, 0].reshape(gu.shape[0], -1)[:, :in_features]
    u = tiles[:, :, 1].reshape(gu.shape[0], -1)[:, :in_features]
    return GATES[gate_act](g) * u


def reference(
    w: torch.Tensor,
    *,
    in_features: int,
    act_out: int,
    cm_out: bool,
    before: Mapping[str, torch.Tensor] | None = None,
    **rest: object,
) -> dict[str, torch.Tensor]:
    """``y = act_out(r + a @ w.T + b)``, torch's Linear on token rows, ``w``
    ``[out, in]`` as torch holds it; ``a = x``, or ``gate(g) * u`` from ``gu``
    (gated, gate_act: silu / gelu_tanh / gelu / relu); ``b`` / ``r`` only
    when the case has them (``rest`` also holds the other parameters). ``cm_out`` returns ``yc [out, lk]`` = ``y.T`` in
    keys ``key_offset .. + tokens - 1``, 0 elsewhere (a fresh region; with
    ``cache_write`` those keys are the region's earlier contents: ``before["yc"]``
    where a chain wrote into a cache it holds); ``batch``
    stacks groups of token rows, each its own ``[out, lk]`` block of ``yc``."""
    gu, b = rest.get("gu"), rest.get("b")
    r = rest.get("r", rest.get("rs"))  # rs: the pitched residual
    a = rest["x"] if gu is None else gated_input(gu, in_features, int(rest.get("gate_act", 0)))
    y = F.linear(a, w, b)
    if r is not None:
        y = y + r
    if cm_out:
        if r is not None or act_out:
            raise ValueError("gemm_tm: cm_out has no residual or act_out")
        tokens, k0 = int(rest["tokens"]), int(rest["key_offset"])
        lk = int(rest["cache_keys"]) or tokens
        yc = torch.zeros((y.shape[0] // tokens, y.shape[1], lk), dtype=y.dtype)
        if before and rest.get("cache_write"):
            yc = before["yc"].reshape(yc.shape).clone()
        yc[:, :, k0 : k0 + tokens] = y.reshape(-1, tokens, y.shape[1]).transpose(1, 2)
        return {"yc": yc.reshape(-1, lk)}
    return {"ys" if rest.get("pitched") else "y": ACTS[act_out](y)}
