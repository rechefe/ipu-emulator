import torch


def reference(
    x: torch.Tensor, w: torch.Tensor, *, heads: int, eps: float, **_params: object
) -> dict[str, torch.Tensor]:
    """Per-head RMSNorm over head_dim 64 (timm RmsNorm / Qwen3 q_norm) of
    token-major ``x [tokens, heads * 64]``, times ``w [64]``, float64."""
    xh = x.reshape(x.shape[0], heads, 64)
    y = xh * torch.rsqrt((xh * xh).mean(dim=-1, keepdim=True) + eps) * w
    return {"y": y.reshape(x.shape)}
