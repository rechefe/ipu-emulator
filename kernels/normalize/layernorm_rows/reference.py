import torch
import torch.nn.functional as F


def reference(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    *,
    features: int,
    eps: float,
    relu: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """torch ``LayerNorm(features)`` over the last axis of ``x [batch, features]``
    (biased variance, eps inside the rsqrt), then relu when ``relu`` is 1, in
    float64."""
    y = F.layer_norm(x, (features,), gamma, beta, eps)
    return {"y": F.relu(y) if relu else y}
