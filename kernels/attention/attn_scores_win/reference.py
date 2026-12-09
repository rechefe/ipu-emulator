import torch

LANES = 128


def reference(q: torch.Tensor, k: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``s[h, w n + i, j] = SUM_c q[w n + i, D h + c] k[w n + j, D h + c]``:
    the scores of each window's queries over its own n keys, in the rows
    ``h 2 np + q`` (phantom query of an odd lq 0), lanes past n 0."""
    heads, d, n, nw = p["heads"], p["head_dim"], p["win"], p["windows"]
    lq = n * nw
    npairs = -(-lq // 2)
    qh = q[:lq, : heads * d].reshape(nw, n, heads, d).permute(2, 0, 1, 3)
    kh = k[:lq, : heads * d].reshape(nw, n, heads, d).permute(2, 0, 3, 1)
    s = (qh @ kh).reshape(heads, lq, n)
    buf = torch.zeros(heads, 2 * npairs, LANES, dtype=s.dtype)
    buf[:, :lq, :n] = s
    return {"s": buf.reshape(-1, LANES)}
