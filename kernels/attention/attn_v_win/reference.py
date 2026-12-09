import torch

LANES = 128


def reference(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[w n + i, D h + c] = rv[h, q] SUM_j e[h, q, j] v[w n + j, D h + c]``
    (q = w n + i): e in attn_softmax_tm's rows ``h 2 np + q`` (lanes = the
    window's keys), rv lane q % 128 of row h nbh + q // 128, v and o
    token-major (heads at stride D)."""
    heads, d, n, nw = p["heads"], p["head_dim"], p["win"], p["windows"]
    lq = n * nw
    eh = e.reshape(heads, -1, LANES)[:, :lq, :n].reshape(heads, nw, n, n)
    r = rv.reshape(heads, -1)[:, :lq].reshape(heads, nw, n, 1)
    vh = v[:lq, : heads * d].reshape(nw, n, heads, d).permute(2, 0, 1, 3)
    o = (eh * r) @ vh  # [h, nw, n, d]
    return {"o": o.permute(1, 2, 0, 3).reshape(lq, heads * d)}
