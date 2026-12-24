import torch


def reference(
    a: torch.Tensor, b: torch.Tensor, *, groups: int, **_params: object
) -> dict[str, torch.Tensor]:
    """``cat((a, b), -1)`` of two token-major maps whose tokens are whole
    rows: ``groups`` tokens, each one's rows of ``a``, then its rows of ``b``."""
    parts = [t.reshape(groups, -1) for t in (a, b)]
    return {"y": torch.cat(parts, dim=1).reshape(-1, a.shape[-1])}
