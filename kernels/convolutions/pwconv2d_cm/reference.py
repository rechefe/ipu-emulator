import torch

ACTS = {
    0: lambda v: v,
    1: torch.nn.functional.silu,
    2: torch.relu,
    3: lambda v: torch.clamp(v, 0.0, 6.0),
}


def reference(
    x: torch.Tensor, wb: torch.Tensor, r: torch.Tensor | None = None, **p: int
) -> dict[str, torch.Tensor]:
    """torch's 1x1 Conv2d (bias wb[:, -1]) on x [cin, h, w], float64, plus the
    residual r [cout, h, w], then the activation (act 0 identity, 1 silu, 2
    relu, 3 relu6)."""
    y = torch.einsum("oc,chw->ohw", wb[:, :-1], x) + wb[:, -1][:, None, None]
    if r is not None:
        y = y + r
    return {"y": ACTS[int(p["act"])](y)}
