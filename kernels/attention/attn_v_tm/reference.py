import torch

HEAD_DIM = 64
LANES = 128


def reference(
    p: torch.Tensor, v: torch.Tensor, *, heads: int, kv_heads: int, lq: int, lk: int, **_params
) -> dict[str, torch.Tensor]:
    """``o[i, 64 h + c] = SUM_s p[h, i, s] v[64 g + c, s]``, g = h // group: p in
    attn_softmax_tm's pair-interleaved rows, v channel-major, o token-major."""
    t, npairs = -(-lk // LANES), -(-lq // 2)
    ph = p.reshape(heads, npairs, t, 2, LANES).permute(0, 1, 3, 2, 4).reshape(heads, 2 * npairs, -1)
    ph = ph[:, :lq, :lk]  # [h, lq, lk]
    vh = v.reshape(kv_heads, HEAD_DIM, lk).repeat_interleave(heads // kv_heads, dim=0)
    o = torch.einsum("hik,hck->ihc", ph, vh)
    return {"o": o.reshape(lq, heads * HEAD_DIM)}
