import torch


def reference(x: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """Every other pixel of every other row from the first: y = x[:, ::2, ::2]
    (the stride-2 'same' conv's sample grid, padding (k - 1) / 2)."""
    return {"y": x[:, ::2, ::2]}
