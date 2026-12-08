import torch

HEAD_DIM = 64
LANES = 128


def reference(
    q: torch.Tensor, k: torch.Tensor, m: torch.Tensor | None = None, **params
) -> dict[str, torch.Tensor]:
    """``s[h, i, s] = SUM_c q[i, 64 h + c] k[s, 64 g + c] + m[i, s]``, g = h // group,
    in attn_scores_tm's pair-interleaved rows (gen.py); phantom query = 0."""
    heads, kv_heads, lq, lk = params["heads"], params["kv_heads"], params["lq"], params["lk"]
    masked = params["masked"]
    group = heads // kv_heads
    t, npairs = -(-lk // LANES), -(-lq // 2)
    qh = q[:, : heads * HEAD_DIM].reshape(lq, heads, HEAD_DIM).permute(1, 0, 2)  # [h, lq, d]
    k, m = k[:, :lk], (m[:, :lk] if m is not None else None)  # kv_tiles: the first lk keys
    kt = torch.zeros(kv_heads * HEAD_DIM, t * LANES, dtype=k.dtype)
    kt[:, :lk] = k
    kt = kt.reshape(kv_heads, HEAD_DIM, -1)
    kt = kt.repeat_interleave(group, dim=0)  # [h, d, t * 128] (zero past lk)
    s = qh @ kt  # [h, lq, t * 128]
    if masked:
        bias = torch.zeros(lq, t * LANES, dtype=s.dtype)
        bias[:, :lk] = m
        s = s + bias[None]
    buf = torch.zeros(heads, 2 * npairs, t * LANES, dtype=s.dtype)
    buf[:, :lq] = s
    blk = buf.reshape(heads, npairs, 2, t, LANES).permute(0, 1, 3, 2, 4)
    return {"s": blk.reshape(-1, LANES)}
