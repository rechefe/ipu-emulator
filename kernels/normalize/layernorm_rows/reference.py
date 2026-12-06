import torch
import torch.nn.functional as F


def reference(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    *,
    features: int,
    eps: float,
    act: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """torch ``LayerNorm(features)`` over the last axis of ``x [batch, features]``
    (biased variance, eps inside the rsqrt), then ``act`` (0 none, 1 relu,
    2 mish, 3 silu, 4 gelu (exact erf)), in float64."""
    y = F.layer_norm(x, (features,), gamma, beta, eps)
    return {"y": (lambda v: v, F.relu, F.mish, F.silu, F.gelu)[act](y)}
