import torch


def reference(
    x: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    wb: torch.Tensor | None = None,
    **p,
) -> dict[str, torch.Tensor]:
    """float64. pool: p[c] = x[c].mean() over the h x w pixels (SE's
    AdaptiveAvgPool2d(1)). fold: wbs = wb with column c (< channels) times
    sigmoid(z[c]), the bias column kept, so that a 1x1 conv with wbs on x
    equals the conv with wb on x * sigmoid(z) per channel."""
    if p["fold"]:
        c = int(p["channels"])
        wbs = wb.clone()
        wbs[:, :c] = wb[:, :c] * torch.sigmoid(z)[None, :]
        return {"wbs": wbs}
    return {"p": x.mean(dim=(1, 2))}
