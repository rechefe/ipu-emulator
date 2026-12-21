import torch


def reference(
    g: torch.Tensor, u: torch.Tensor, *, channels: int, tokens: int, **_params: object
) -> dict[str, torch.Tensor]:
    """y = silu(g) * u, silu(x) = x * sigmoid(x), in float64."""
    return {"y": torch.nn.functional.silu(g) * u}
