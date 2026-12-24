import torch

LANES = 128


def reference(
    q: torch.Tensor, k: torch.Tensor, m: torch.Tensor | None = None, **p
) -> dict[str, torch.Tensor]:
    """``s[h, i, s] = SUM_c q[i, D h + c] k[D g + c, s]`` (g = h // group), then with
    softcap_inv > 0 ``tanh(s * softcap_inv)``, then ``+ m * (softcap_inv or 1)``;
    in the pair-interleaved rows (attn_scores_tm/gen.py), phantom query 0.

    Softcap: softcap_inv = scale / cap, so that attn_softmax_tm with exp2_scale
    = cap log2(e) gives Gemma-2's ``softmax(cap tanh(scale q k / cap) + m scale)``
    (test_attn_scores_hd.py checks that against torch)."""
    batch, d, lq, lk = p["batch"], p["head_dim"], p["lq"], p["lk"]
    heads, kv = batch * p["heads"], batch * p["kv_heads"]  # numbered through the batches
    sci = p["softcap_inv"]
    t, npairs = -(-lk // LANES), -(-lq // 2)
    qh = q[:, : p["heads"] * d].reshape(batch, lq, -1, d).transpose(1, 2).reshape(heads, lq, d)
    k, m = k[:, :lk], (m[:, :lk] if m is not None else None)  # kv_tiles: the first lk keys
    kh = k.reshape(kv, d, lk).repeat_interleave(heads // kv, dim=0)
    s = qh @ kh  # [h, lq, lk]
    if sci:
        s = torch.tanh(s * sci)
    if p["masked"]:
        s = s + m[None] * (sci if sci else 1.0)
    buf = torch.zeros(heads, 2 * npairs, t * LANES, dtype=s.dtype)
    buf[:, :lq, :lk] = s
    blk = buf.reshape(heads, npairs, 2, t, LANES).permute(0, 1, 3, 2, 4)
    return {"s": blk.reshape(-1, LANES)}
