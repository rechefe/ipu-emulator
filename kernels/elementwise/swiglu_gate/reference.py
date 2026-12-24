import torch

F = torch.nn.functional

#: Each ``gate`` (its ``ACTIVATE.EXACT`` id) in torch.
GATES = {
    0: lambda x: x,
    1: torch.relu,
    3: torch.sigmoid,
    4: torch.tanh,
    5: F.gelu,
    11: F.silu,
    13: F.mish,
    14: lambda x: F.gelu(x, approximate="tanh"),
}


def reference(
    g: torch.Tensor, u: torch.Tensor, *, channels: int, tokens: int, gate: int, **_params: object
) -> dict[str, torch.Tensor]:
    """``y = gate(g) * u`` (silu: SwiGLU's), in float64."""
    return {"y": GATES[gate](g) * u}
