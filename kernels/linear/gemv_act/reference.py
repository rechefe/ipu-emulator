import torch
import torch.nn.functional as F

#: The activations by their ``act_in`` / ``act_out`` code.
_ACTS = {0: lambda v: v, 1: F.relu, 2: F.mish}


def reference(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    *,
    act_in: int,
    act_out: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """``y = act_out(act_in(x) @ w.T + b)``: torch ``Linear`` on a batch of
    rows, ``x [batch, in]``, ``w [out, in]`` as torch holds it, ``b [out]``;
    an activation is 0 none, 1 relu, 2 mish. float64."""
    return {"y": _ACTS[act_out](F.linear(_ACTS[act_in](x), w, b))}
