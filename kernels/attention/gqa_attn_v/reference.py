import torch


def reference(
    p: torch.Tensor, v: torch.Tensor, *, heads: int, kv_heads: int, head_dim: int, **_params
) -> dict[str, torch.Tensor]:
    """GQA attention output ``o[h, c, i] = SUM_s p[h, s, i] * v[h // group, c, s]``.

    ``p`` is key-major ``[heads, lk, lq]``, ``v`` channel-major
    ``[kv_heads * head_dim, lk]``; each KV head serves ``heads / kv_heads``
    consecutive query heads. ``o`` is channel-major ``[heads * head_dim, lq]``."""
    lk = p.shape[1]
    vh = v.reshape(kv_heads, head_dim, lk).repeat_interleave(heads // kv_heads, dim=0)
    o = torch.einsum("hsi,hcs->hci", p, vh)
    return {"o": o.reshape(heads * head_dim, -1)}
