import torch


def reference(x: torch.Tensor, *, rows: int, s: float, u: float) -> dict[str, torch.Tensor]:
    """mid = x * s, then y = relu(mid * u); the harness rounds each output to
    the case's variant before it compares."""
    mid = x.double() * s
    return {"mid": mid, "y": torch.relu(mid * u)}
