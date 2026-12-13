import torch


def reference(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    head_dim: int,
    start: int,
    features: int,
    **_params: object,
) -> dict[str, torch.Tensor]:
    """Half-split RoPE of the features ``start .. start + 128 ceil(features / 128)`` of
    token-major ``x [tokens, width]`` (0 past width), per head_dim block:
    ``y = x * cos + rotate_half(x) * sin`` with ``rotate_half(x) =
    cat(-x2, x1)``; ``cos`` / ``sin`` ``[tokens, 128]`` hold each lane's
    value (the first head_dim lanes are one head's; head_dim 256:
    lane i is pair i of both halves). float64."""
    tokens, width = x.shape
    span = 128 * -(-features // 128)
    seg = torch.zeros(tokens, span, dtype=x.dtype)
    have = max(0, min(width - start, span))
    seg[:, :have] = x[:, start : start + have]
    heads = seg.reshape(tokens, span // head_dim, head_dim)
    half = head_dim // 2
    rot = torch.cat((-heads[..., half:], heads[..., :half]), dim=-1)
    if head_dim > 128:  # the 128 lanes are the pairs i = 0 .. 127, shared by both halves
        cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)
    c = cos[:, None, :head_dim]
    s = sin[:, None, :head_dim]
    return {"y": (heads * c + rot * s).reshape(tokens, span)}
