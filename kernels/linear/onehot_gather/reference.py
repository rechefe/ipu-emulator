import torch


def reference(idx: torch.Tensor, *, classes: int, **_p: object) -> dict[str, torch.Tensor]:
    """``x [tokens, classes] = relu(1 - (v - idx[t])^2)``: the one-hot of
    integer-valued ``idx`` (zero rows for one outside [0, classes)). float64."""
    v = torch.arange(classes, dtype=torch.float64)
    return {"x": torch.clamp(1.0 - (v[None, :] - idx[:, None]) ** 2, min=0.0)}
