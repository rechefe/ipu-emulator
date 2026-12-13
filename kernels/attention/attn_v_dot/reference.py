import torch

LANES = 128


def reference(e: torch.Tensor, rv: torch.Tensor, v: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``o[i, c] = rv[i] SUM_s e[i, s] v[s, c]``: e pair-interleaved (heads
    1), rv lane i % 128 of row i // 128, v and o token-major."""
    lq, lk = p["lq"], p["lk"]
    t, npairs = -(-lk // LANES), -(-lq // 2)
    eh = e.reshape(npairs, t, 2, LANES).permute(0, 2, 1, 3).reshape(2 * npairs, -1)[:lq, :lk]
    r = rv.reshape(-1)[:lq]
    return {"o": (eh @ v[:lk]) * r[:, None]}
