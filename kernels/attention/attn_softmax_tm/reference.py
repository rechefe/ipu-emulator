import torch

LANES = 128


def reference(
    s: torch.Tensor, *, heads: int, lq: int, lk: int, exp2_scale: float, **_params
) -> dict[str, torch.Tensor]:
    """Per row of the pair-interleaved layout (attn_scores_tm/gen.py, phantom
    queries included): ``e = 2^(c (s - max))`` over its lk keys (0 past lk)
    and ``rv = 1 / SUM e`` at row ``h * nbh + q // 64``, lane ``2 (q % 64) + m``
    (0 elsewhere), ``maxv`` the row max of s in rv's layout;
    ``e * rv = softmax(c ln 2 s)``."""
    t, npq = -(-lk // LANES), -(-lq // 2)
    nbh = -(-npq // 64)
    rows = s.reshape(heads, npq, t, 2, LANES).permute(0, 1, 3, 2, 4).reshape(heads, npq, 2, -1)
    x = rows[..., :lk] * exp2_scale
    e = torch.zeros_like(rows)
    e[..., :lk] = torch.exp2(x - x.max(dim=-1, keepdim=True).values)
    total = e.sum(dim=-1)  # [heads, npq, 2]
    rv = torch.zeros(heads, nbh * 64, 2, dtype=s.dtype)
    rv[:, :npq] = 1.0 / total
    maxv = torch.zeros(heads, nbh * 64, 2, dtype=s.dtype)
    maxv[:, :npq] = rows[..., :lk].max(dim=-1).values
    back = e.reshape(heads, npq, 2, t, LANES).permute(0, 1, 3, 2, 4)
    return {
        "e": back.reshape(-1, LANES),
        "rv": rv.reshape(heads * nbh, LANES),
        "maxv": maxv.reshape(heads * nbh, LANES),
    }
