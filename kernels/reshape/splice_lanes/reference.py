import torch


def reference(
    a: torch.Tensor, b: torch.Tensor | None = None, *, start: int, take: int, **_params: object
) -> dict[str, torch.Tensor]:
    """``take`` features of ``a`` from ``start`` on, then ``b``'s."""
    part = a[:, start : start + take]
    return {"y": part if b is None else torch.cat([part, b], dim=1)}
