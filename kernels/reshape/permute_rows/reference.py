import torch


def reference(x: torch.Tensor, *, rows: int, **params: int) -> dict[str, torch.Tensor]:
    """The blocks of ``rows`` rows of ``x`` that the four loops step
    through from ``start``."""
    n, s = ([int(params[f"{k}{i}"]) for i in range(4)] for k in "ns")
    index = torch.arange(rows)
    for count, step in zip(reversed(n), reversed(s), strict=True):
        index = (torch.arange(count)[:, None] * step + index).reshape(-1)
    return {"y": x[int(params["start"]) + index]}
