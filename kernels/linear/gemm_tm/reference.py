import torch
import torch.nn.functional as F

LANES = 128

#: act_out by its code: 0 none, 1 silu, 2 gelu_tanh, 3 relu.
ACTS = {
    0: lambda v: v,
    1: F.silu,
    2: lambda v: F.gelu(v, approximate="tanh"),
    3: F.relu,
}


def gated_input(gu: torch.Tensor, in_features: int) -> torch.Tensor:
    """``silu(g) * u`` from gemm_tm's ``gu`` layout: per token the 128-lane
    tiles of g and u alternate (``pack.concat_gate_up``)."""
    ct = -(-in_features // LANES)
    tiles = gu.reshape(gu.shape[0], ct, 2, LANES)
    g = tiles[:, :, 0].reshape(gu.shape[0], -1)[:, :in_features]
    u = tiles[:, :, 1].reshape(gu.shape[0], -1)[:, :in_features]
    return F.silu(g) * u


def reference(
    w: torch.Tensor, *, in_features: int, act_out: int, cm_out: bool, **rest: object
) -> dict[str, torch.Tensor]:
    """``y = act_out(r + a @ w.T + b)``, torch's Linear on token rows, ``w``
    ``[out, in]`` as torch holds it; ``a = x``, or ``silu(g) * u`` from ``gu``
    (gated); ``b`` / ``r`` only when the case has them (``rest`` also holds
    the other parameters). ``cm_out`` returns ``yc [out, lk]`` = ``y.T`` in
    keys ``key_offset .. + tokens - 1``, 0 elsewhere (a fresh region; with
    ``cache_write`` those keys are the region's earlier contents)."""
    gu, b, r = rest.get("gu"), rest.get("b"), rest.get("r")
    a = rest["x"] if gu is None else gated_input(gu, in_features)
    y = F.linear(a, w, b)
    if r is not None:
        y = y + r
    if cm_out:
        if r is not None or act_out:
            raise ValueError("gemm_tm: cm_out has no residual or act_out")
        tokens, k0 = int(rest["tokens"]), int(rest["key_offset"])
        lk = int(rest["cache_keys"]) or tokens
        yc = torch.zeros((y.shape[1], lk), dtype=y.dtype)
        yc[:, k0 : k0 + tokens] = y.T
        return {"yc": yc}
    return {"y": ACTS[act_out](y)}
