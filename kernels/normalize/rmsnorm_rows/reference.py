import torch


def reference(
    x: torch.Tensor,
    w: torch.Tensor | None = None,
    ws: torch.Tensor | None = None,
    *,
    eps: float,
    weight: bool,
    modulate: bool = False,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """LlamaRMSNorm over the last axis of token-major ``x [tokens, features]``
    in float64: ``y = x * rsqrt(mean_f x^2 + eps) * w`` (plain w, no mean
    subtraction); ``weight`` false drops the ``w`` factor (folded into the
    next GEMM on the host); ``modulate`` is pi0.5's adaRMS (openpi gemma.py
    RMSNorm with a cond): ``y = n * (1 + scale) + shift`` with ``ws = [1 +
    scale, shift]``."""
    y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    if modulate:
        return {"y": y * ws[0] + ws[1]}
    return {"y": y * w if weight else y}
