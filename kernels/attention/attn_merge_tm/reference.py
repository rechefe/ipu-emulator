import torch

LANES = 128


def reference(oc: torch.Tensor, mc: torch.Tensor, rc: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[i, D h + :] = SUM_c w_c o_c[i, D h + :]``, ``w_c = l_c 2^(c m_c) /
    SUM_j l_j 2^(c m_j)`` (``l = 1 / rv``, ``c = exp2_scale``), the stats lane
    ``i % 128`` of row ``c heads nbh + h nbh + i // 128``."""
    chunks, heads, d, lq = p["chunks"], p["heads"], p["head_dim"], p["lq"]
    m = mc.reshape(chunks, heads, -1)[..., :lq]
    lsum = 1.0 / rc.reshape(chunks, heads, -1)[..., :lq]
    x = m * p["exp2_scale"]
    u = lsum * torch.exp2(x - x.max(dim=0, keepdim=True).values)
    w = u / u.sum(dim=0, keepdim=True)  # [chunks, heads, lq]
    o = oc.reshape(chunks, lq, heads, d)
    out = torch.einsum("chi,cihd->ihd", w, o)
    return {"o": out.reshape(lq, heads * d)}
