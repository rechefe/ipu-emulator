import torch

LANES = 128


def reference(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[i, D h + c] = rv[h, i] SUM_s e[h, i, s] v[D g + c, s]`` (g = h // group):
    e pair-interleaved, rv lane i % 128 of row h * nbh + i // 128, v
    channel-major, o token-major (heads at stride D)."""
    heads, kv, d, lq, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"]
    t, npairs = -(-lk // LANES), -(-lq // 2)
    eh = e.reshape(heads, npairs, t, 2, LANES).permute(0, 1, 3, 2, 4).reshape(heads, 2 * npairs, -1)
    eh = eh[:, :lq, :lk]
    r = rv.reshape(heads, -1)[:, :lq]
    vh = v[:, :lk].reshape(kv, d, lk).repeat_interleave(heads // kv, dim=0)
    o = torch.einsum("hik,hck->ihc", eh, vh) * r.T[:, :, None]
    return {"o": o.reshape(lq, heads * d)}
