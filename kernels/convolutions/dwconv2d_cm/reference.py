import torch
import torch.nn.functional as F

ACTS = {
    0: lambda v: v,
    1: F.silu,
    2: torch.relu,
    3: lambda v: torch.clamp(v, 0.0, 6.0),
}


def reference(x: torch.Tensor, wb: torch.Tensor, **p: int) -> dict[str, torch.Tensor]:
    """torch's depthwise Conv2d (groups = channels, stride 1, padding (k - 1)
    / 2, bias wb[:, -1]) on x [C, h, w], float64, then the activation (act 0
    identity, 1 silu, 2 relu, 3 relu6)."""
    c, k = x.shape[0], int(p["k"])
    weight = wb[:, :-1].reshape(c, 1, k, k)
    y = F.conv2d(x[None], weight, wb[:, -1], padding=(k - 1) // 2, groups=c)[0]
    return {"y": ACTS[int(p["act"])](y)}
