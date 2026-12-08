import torch


def reference(
    x_cm: torch.Tensor | None = None, x_tm: torch.Tensor | None = None, **p: int
) -> dict[str, torch.Tensor]:
    """tm -> cm: y[c, i, j] = x[i, j, c]; cm -> tm: y[i, j, c] = x[c, s i, s j]."""
    if x_tm is not None:
        return {"y_cm": x_tm.permute(2, 0, 1)}
    s = int(p["stride"])
    return {"y_tm": x_cm.permute(1, 2, 0)[::s, ::s]}
