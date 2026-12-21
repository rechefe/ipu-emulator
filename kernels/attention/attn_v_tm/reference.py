import torch

HEAD_DIM = 64
LANES = 128


def reference(
    e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor, **params
) -> dict[str, torch.Tensor]:
    """``o[i, 64 h + c] = rv[h, i] SUM_s e[h, i, s] v[64 g + c, s]``, g = h // group:
    e in attn_softmax_tm's pair-interleaved rows, rv its rows (lane 2 (q % 64)
    + m of row h * nbh + q // 64), v channel-major, o token-major."""
    heads, kv_heads, lq, lk = params["heads"], params["kv_heads"], params["lq"], params["lk"]
    t, npairs = -(-lk // LANES), -(-lq // 2)
    eh = e.reshape(heads, npairs, t, 2, LANES).permute(0, 1, 3, 2, 4).reshape(heads, 2 * npairs, -1)
    eh = eh[:, :lq, :lk]  # [h, lq, lk]
    r = rv.reshape(heads, -1)[:, :lq]  # [h, lq]
    vh = v[:, :lk].reshape(kv_heads, HEAD_DIM, lk).repeat_interleave(heads // kv_heads, dim=0)
    o = torch.einsum("hik,hck->ihc", eh, vh) * r.T[:, :, None]
    return {"o": o.reshape(lq, heads * HEAD_DIM)}
