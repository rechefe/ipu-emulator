import torch


def reference(
    q: torch.Tensor, k: torch.Tensor, m: torch.Tensor | None = None, **params
) -> dict[str, torch.Tensor]:
    """Key-major GQA scores ``s[h, s, i] = scale * q[h, :, i] . k[h // group, s, :] + m[s, i]``.

    ``q`` is channel-major ``[heads * head_dim, lq]``, ``k`` key-major
    ``[kv_heads, lk, head_dim]``; each KV head serves ``heads / kv_heads``
    consecutive query heads (``repeat_interleave``, as SmolVLA expands K).
    ``m`` (only when ``masked``) is the key-major ``[lk, lq]`` bias."""
    heads, head_dim = params["heads"], params["head_dim"]
    qh = q.reshape(heads, head_dim, q.shape[-1])
    kh = k.repeat_interleave(heads // params["kv_heads"], dim=0)  # [heads, lk, head_dim]
    s = params["scale"] * torch.einsum("hci,hsc->hsi", qh, kh)
    if params["masked"]:
        s = s + m
    return {"s": s}
