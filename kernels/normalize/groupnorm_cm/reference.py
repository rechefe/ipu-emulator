import torch
import torch.nn.functional as F

ACTS = {
    0: lambda v: v,
    1: torch.relu,
    2: F.mish,
    3: F.silu,
    4: F.gelu,
}


def reference(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, **p
) -> dict[str, torch.Tensor]:
    """torch's GroupNorm (biased variance, eps) on x [C, h, w], float64, then
    the activation (groupnorm_mish_tm's codes: 0 none, 1 relu, 2 mish, 3
    silu, 4 gelu)."""
    y = F.group_norm(x[None], int(p["groups"]), gamma, beta, float(p["eps"]))[0]
    return {"y": ACTS[int(p["act"])](y)}
