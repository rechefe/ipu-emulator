import torch


def reference(
    x: torch.Tensor, *, rows: int, step: int, s: float, u: float
) -> dict[str, torch.Tensor]:
    """y[i] = relu(u * s * x[(i * step) % rows]); the harness rounds y to the
    case's variant before it compares (pad is scratch: not compared)."""
    order = (torch.arange(rows, dtype=torch.int64) * step) % rows
    pad = x.double() * s
    return {"y": torch.relu(pad[order] * u)}
