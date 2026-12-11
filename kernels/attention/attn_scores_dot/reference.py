import torch

LANES = 128


def reference(q: torch.Tensor, k: torch.Tensor, **p) -> dict[str, torch.Tensor]:
    """``s[i, s] = SUM_c q[i, c] k[s, c]`` over the 512 channels, in
    attn_softmax_tm's pair-interleaved rows (heads 1), lanes past lk and the
    phantom query of an odd lq 0."""
    lq, lk = p["lq"], p["lk"]
    t, npairs = -(-lk // LANES), -(-lq // 2)
    s = q[:lq] @ k[:lk].T
    buf = torch.zeros(2 * npairs, t * LANES, dtype=s.dtype)
    buf[:lq, :lk] = s
    blk = buf.reshape(npairs, 2, t, LANES).permute(0, 2, 1, 3)
    return {"s": blk.reshape(-1, LANES)}
