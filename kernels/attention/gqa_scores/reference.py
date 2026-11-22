import torch


def packing(heads: int, kv_heads: int, lq: int, pack_heads: int = 1) -> tuple[int, int]:
    """``(hpr, units)``: heads per packed row and packed rows per KV group (kernel.toml)."""
    group = heads // kv_heads
    hpr = max(1, min(group, 128 // lq)) if pack_heads else 1
    return hpr, -(-group // hpr)


def pack(
    per_head: torch.Tensor, filler: torch.Tensor, *, heads: int, kv_heads: int, pack_heads: int = 1
):
    """``[heads, rows, lq]`` -> the packed ``[blocks, rows, hpr * lq]``: block
    g * units + k, lane slot m = head g * group + k * hpr + m; an empty slot
    of a group's last block holds ``filler`` ``[rows, lq]``."""
    lq = per_head.shape[-1]
    hpr, units = packing(heads, kv_heads, lq, pack_heads)
    group = heads // kv_heads
    out = filler.expand(kv_heads * units, hpr, *filler.shape).clone()
    for h in range(heads):
        g, j = divmod(h, group)
        k, m = divmod(j, hpr)
        out[g * units + k, m] = per_head[h]
    return out.permute(0, 2, 1, 3).reshape(kv_heads * units, per_head.shape[1], hpr * lq)


def reference(
    q: torch.Tensor, k: torch.Tensor, m: torch.Tensor | None = None, **params
) -> dict[str, torch.Tensor]:
    """Key-major GQA scores ``s[h, s, i] = scale * q[h, :, i] . k[h // group, s, :] + m[s, i]``,
    heads packed in the lanes.

    ``q`` is channel-major ``[heads * head_dim, lq]``, ``k`` key-major
    ``[kv_heads, lk, head_dim]``; each KV head serves ``heads / kv_heads``
    consecutive query heads (``repeat_interleave``, as SmolVLA expands K).
    ``m`` (only when ``masked``) is the key-major ``[lk, lq]`` bias. The
    result is :func:`pack`'s ``[blocks, lk, hpr * lq]``; an empty slot scores
    a zero query: ``m`` (or 0)."""
    heads, kv, head_dim = params["heads"], params["kv_heads"], params["head_dim"]
    lq, lk = q.shape[-1], k.shape[1]
    qh = q.reshape(heads, head_dim, lq)
    kh = k.repeat_interleave(heads // kv, dim=0)  # [heads, lk, head_dim]
    s = params["scale"] * torch.einsum("hci,hsc->hsi", qh, kh)
    filler = torch.zeros(lk, lq, dtype=s.dtype)
    if params["masked"]:
        s = s + m
        filler = filler + m
    return {"s": pack(s, filler, heads=heads, kv_heads=kv, pack_heads=params["pack_heads"])}
