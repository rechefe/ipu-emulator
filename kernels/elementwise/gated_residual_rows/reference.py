import torch


def reference(
    y: torch.Tensor, r: torch.Tensor, gate: torch.Tensor, act: int = 0, **_params: object
) -> dict[str, torch.Tensor]:
    """openpi's ``_gated_residual(x, y, gate) = x + y * gate`` on token-major
    rows (r is the residual x, gate per feature), then the activation (act 1:
    relu, ResNet's block exit), float64."""
    out = r + y * gate
    return {"out": torch.relu(out) if act == 1 else out}
