import torch


def reference(
    x: torch.Tensor, weight: torch.Tensor, *, eps: float, **_params: object
) -> dict[str, torch.Tensor]:
    """LlamaRMSNorm down the channels (dim 0), per token, in float64.

    y[c, t] = weight[c] * x[c, t] * rsqrt(mean_c x[c, t]^2 + eps), plain
    weight (not 1 + weight), no mean subtraction. As the kernel's guarded
    rsqrt does, a non-positive argument (eps = 0 and an all-zero token) gives
    0 rather than inf/NaN."""
    ms = (x * x).mean(dim=0, keepdim=True) + eps
    inv = torch.where(ms > 0, torch.rsqrt(ms), torch.zeros_like(ms))
    return {"y": weight[:, None] * x * inv}
