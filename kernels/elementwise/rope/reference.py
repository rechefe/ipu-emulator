import torch


def reference(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, heads: int, head_dim: int, **_params
) -> dict[str, torch.Tensor]:
    """Half-split RoPE on channel-major x ``[heads * head_dim, tokens]``.

    Per head: ``y[:half] = x1 * cos - x2 * sin``, ``y[half:] = x2 * cos + x1 * sin``,
    with ``x1 = x[:half]``, ``x2 = x[half:]`` and ``cos``/``sin`` ``[half, tokens]``
    shared by every head (computed in float64)."""
    tokens = x.shape[-1]
    half = head_dim // 2
    xh = x.reshape(heads, 2, half, tokens)
    x1, x2 = xh[:, 0], xh[:, 1]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return {"y": torch.stack((y1, y2), dim=1).reshape(heads * head_dim, tokens)}
