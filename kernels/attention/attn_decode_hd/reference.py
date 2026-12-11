import math

import torch


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[D h + c] = SUM_s softmax_s(q_h . k_g[:, s] * exp2_scale * ln 2) v_g[c, s]``
    over the first lk cached keys (g = h // group); q / o token-major, k / v
    channel-major (row D g + c, keys in the columns)."""
    heads, kv, d, lk = p["heads"], p["kv_heads"], p["head_dim"], p["lk"]
    qh = q[0, : heads * d].reshape(heads, d)
    kh = k[:, :lk].reshape(kv, d, lk).repeat_interleave(heads // kv, dim=0)
    vh = v[:, :lk].reshape(kv, d, lk).repeat_interleave(heads // kv, dim=0)
    s = torch.einsum("hc,hck->hk", qh, kh)
    pr = torch.softmax(s * (p["exp2_scale"] * math.log(2.0)), dim=-1)
    return {"o": torch.einsum("hk,hck->hc", pr, vh).reshape(1, heads * d)}
