import torch
import torch.nn.functional as F

#: act_out by its code (gemm_tm's).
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


def reference(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None,
    r: torch.Tensor | None = None,
    *,
    act_out: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """``y = act_out(r + x @ w.T + b)``: torch's Linear on token rows, ``w``
    ``[out, in]`` as torch holds it."""
    y = F.linear(x, w, b)
    return {"y": ACTS[act_out](y if r is None else y + r)}
