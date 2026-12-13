import torch


def reference(
    x: torch.Tensor, s: torch.Tensor, *, gate: int, **_params: object
) -> dict[str, torch.Tensor]:
    """Squeeze-excite's scale on a ``[rows, features]`` map: ``x * gate(s)``,
    gate 0 none, 1 sigmoid (torchvision SqueezeExcitation's ``scale *
    input``), float64."""
    g = torch.sigmoid(s) if gate else s
    return {"out": x * g.reshape(1, -1)}
