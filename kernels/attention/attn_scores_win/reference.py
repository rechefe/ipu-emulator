import torch

LANES = 128


def reference(q: torch.Tensor, k: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``s[h, w nq + i, j] = SUM_c q[w nq + i, D h + c] k[w n + j, D h + c]``:
    the scores of each window's nq queries (n, or n / 4 pooled) over its own
    n keys, in the rows
    ``h 2 np + q`` (phantom query of an odd lq 0), lanes past n 0."""
    heads, d, n, nw = p["heads"], p["head_dim"], p["win"], p["windows"]
    nq = n // p.get("q_stride", 1) ** 2
    lq = nq * nw
    npairs = -(-lq // 2)
    qh = q[:lq, : heads * d].reshape(nw, nq, heads, d).permute(2, 0, 1, 3)
    kh = k[: nw * n, : heads * d].reshape(nw, n, heads, d).permute(2, 0, 3, 1)
    s = (qh @ kh).reshape(heads, lq, n)
    buf = torch.zeros(heads, 2 * npairs, LANES, dtype=s.dtype)
    buf[:, :lq, :n] = s
    return {"s": buf.reshape(-1, LANES)}
