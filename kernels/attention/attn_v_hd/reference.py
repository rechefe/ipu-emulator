import torch

LANES = 128


def reference(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[i, D h + c] = rv[h, i] SUM_s e[h, i, s] v[D g + c, s]`` (g = h // group):
    e pair-interleaved, rv lane i % 128 of row h * nbh + i // 128, v
    channel-major, o token-major (heads at stride D)."""
    batch, d, lq, lk = p["batch"], p["head_dim"], p["lq"], p["lk"]
    heads, kv = batch * p["heads"], batch * p["kv_heads"]  # numbered through the batches
    t, npairs = -(-lk // LANES), -(-lq // 2)
    eh = e.reshape(heads, npairs, t, 2, LANES).permute(0, 1, 3, 2, 4).reshape(heads, 2 * npairs, -1)
    eh = eh[:, :lq, :lk]
    r = rv.reshape(heads, -1)[:, :lq]
    vh = v[:, :lk].reshape(kv, d, lk).repeat_interleave(heads // kv, dim=0)
    o = torch.einsum("hik,hck->ihc", eh, vh) * r.T[:, :, None]
    stacked = o.reshape(lq, batch, -1).transpose(0, 1)  # [batch, lq, heads d]
    return {"o": stacked.reshape(batch * lq, -1)}
