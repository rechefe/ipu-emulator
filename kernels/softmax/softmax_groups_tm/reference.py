"""softmax_groups_tm's golden: softmax over contiguous groups of `group`
features, then the unimix (DreamerV3 ``(1 - u) * softmax + u / G``)."""

from __future__ import annotations

import math

import torch


def reference(  # noqa: PLR0913 -- one keyword per kernel parameter
    x: torch.Tensor,
    *,
    rows: int,
    features: int,
    group: int,
    exp2_scale: float,
    mix_keep: float,
    mix_floor: float,
    **_params: object,
) -> dict[str, torch.Tensor]:
    if features % group:
        raise ValueError(f"features {features} is not a multiple of group {group}")
    t = x * (exp2_scale / math.log2(math.e))
    p = torch.softmax(t.reshape(rows, features // group, group), dim=-1).reshape(rows, features)
    return {"y": p / mix_keep + mix_floor}
