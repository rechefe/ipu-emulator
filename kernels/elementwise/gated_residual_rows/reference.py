import torch


def reference(
    y: torch.Tensor, r: torch.Tensor, gate: torch.Tensor, **_params: object
) -> dict[str, torch.Tensor]:
    """openpi's ``_gated_residual(x, y, gate) = x + y * gate`` on token-major
    rows (r is the residual x, gate per feature), float64."""
    return {"out": r + y * gate}
