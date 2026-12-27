import torch
import torch.nn.functional as F


def reference(
    x_full: torch.Tensor | None = None,
    x_rows: torch.Tensor | None = None,
    *,
    count: int,
    width: int,
    slots: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """The vectors of ``x_full`` a row each, or ``x_rows`` side by side."""
    if x_full is not None:
        return {"y_rows": x_full.reshape(-1, width)[:count]}
    assert x_rows is not None
    padded = F.pad(x_rows, (0, 0, 0, -count % slots))
    return {"y_full": padded.reshape(-1, slots * width)}
