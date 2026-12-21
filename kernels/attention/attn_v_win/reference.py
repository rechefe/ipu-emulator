import torch

LANES = 128


def reference(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[w nq + i, D h + c] = rv[h, q] SUM_j e[h, q, j] v[w n + j, D h + c]``
    (q = w nq + i; nq = n, or n / 4 pooled): e in attn_softmax_tm's rows ``h 2 np + q`` (lanes = the
    window's keys), rv lane q % 128 of row h nbh + q // 128, v and o
    token-major (heads at stride D)."""
    heads, d, n, nw = p["heads"], p["head_dim"], p["win"], p["windows"]
    nq = n // p.get("q_stride", 1) ** 2
    lq = nq * nw
    eh = e.reshape(heads, -1, LANES)[:, :lq, :n].reshape(heads, nw, nq, n)
    r = rv.reshape(heads, -1)[:, :lq].reshape(heads, nw, nq, 1)
    vh = v[: nw * n, : heads * d].reshape(nw, n, heads, d).permute(2, 0, 1, 3)
    o = (eh * r) @ vh  # [h, nw, nq, d]
    return {"o": o.permute(1, 2, 0, 3).reshape(lq, heads * d)}
