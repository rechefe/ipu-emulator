import torch


def unpack(
    p: torch.Tensor, *, heads: int, kv_heads: int, lq: int, pack_heads: int = 1
) -> torch.Tensor:
    """gqa_scores' packed ``[blocks, lk, hpr * lq]`` -> ``[heads, lk, lq]``:
    block g * units + k, lane slot m = head g * group + k * hpr + m."""
    group = heads // kv_heads
    hpr = max(1, min(group, 128 // lq)) if pack_heads else 1
    units = -(-group // hpr)
    out = []
    for h in range(heads):
        g, j = divmod(h, group)
        k, m = divmod(j, hpr)
        out.append(p[g * units + k, :, m * lq : (m + 1) * lq])
    return torch.stack(out)


def reference(
    p: torch.Tensor, v: torch.Tensor, *, heads: int, kv_heads: int, head_dim: int, lq: int, **params
) -> dict[str, torch.Tensor]:
    """GQA attention output ``o[h, c, i] = SUM_s p[h, s, i] * v[h // group, c, s]``.

    ``p`` is key-major, heads packed in the lanes (:func:`unpack`), ``v``
    channel-major ``[kv_heads * head_dim, lk]``; each KV head serves
    ``heads / kv_heads`` consecutive query heads. ``o`` is channel-major
    ``[heads * head_dim, lq]``."""
    ph = unpack(p, heads=heads, kv_heads=kv_heads, lq=lq, pack_heads=params["pack_heads"])
    lk = ph.shape[1]
    vh = v.reshape(kv_heads, head_dim, lk).repeat_interleave(heads // kv_heads, dim=0)
    o = torch.einsum("hsi,hcs->hci", ph, vh)
    return {"o": o.reshape(heads * head_dim, -1)}
