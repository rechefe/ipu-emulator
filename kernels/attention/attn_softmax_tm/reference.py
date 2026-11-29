import math

import torch

LANES = 128


def reference(
    s: torch.Tensor, *, heads: int, lq: int, lk: int, exp2_scale: float, **_params
) -> dict[str, torch.Tensor]:
    """``p = softmax(exp2_scale * ln 2 * s)`` over the lk keys of every row of
    the pair-interleaved layout (attn_scores_tm/gen.py); lanes past lk 0."""
    t = -(-lk // LANES)
    rows = s.reshape(-1, t, 2, LANES).permute(0, 2, 1, 3).reshape(-1, t * LANES)
    p = torch.zeros_like(rows)
    p[:, :lk] = torch.softmax(rows[:, :lk] * (exp2_scale * math.log(2.0)), dim=-1)
    back = p.reshape(-1, 2, t, LANES).permute(0, 2, 1, 3)
    return {"p": back.reshape(-1, LANES)}
