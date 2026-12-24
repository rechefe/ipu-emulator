import math

import torch

F = torch.nn.functional

#: Each ``act`` (its ``ACTIVATE.EXACT`` id) in torch.
ACTS = {
    0: lambda x: x,
    1: torch.relu,
    2: F.relu6,
    3: torch.sigmoid,
    4: torch.tanh,
    5: F.gelu,
    6: F.softplus,
    7: F.elu,
    8: lambda x: torch.exp(x * math.log(2)),
    9: torch.reciprocal,
    10: torch.rsqrt,
    11: F.silu,
    13: F.mish,
    14: lambda x: F.gelu(x, approximate="tanh"),
}


def reference(
    x: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor | None = None,
    *,
    batch: int,
    act: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """``act(x * s + c)``, ``x`` in ``batch`` groups of rows, ``s`` and ``c`` a
    row a group (DiT's ``modulate``), float64."""
    y = x.reshape(batch, -1, x.shape[-1]) * s[:, None]
    if c is not None:
        y = y + c[:, None]
    return {"out": ACTS[act](y).reshape(x.shape)}
