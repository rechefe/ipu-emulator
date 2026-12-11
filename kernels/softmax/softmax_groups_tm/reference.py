"""softmax_groups_tm's golden: softmax over contiguous groups of `group`
features, then the unimix (DreamerV3 ``(1 - u) * softmax + u / G``), on
x / y ``[rows, features]`` (xt / yt when tile_packed). The tile layout (n =
128 // G whole groups a tile, padding lanes past them) is pack.py's; the
padding is no part of y."""

from __future__ import annotations

import math

import torch


def reference(  # noqa: PLR0913 -- one keyword per kernel parameter
    x: torch.Tensor | None = None,
    *,
    rows: int,
    features: int,
    group: int,
    exp2_scale: float,
    mix_keep: float,
    mix_floor: float,
    xt: torch.Tensor | None = None,
    tile_packed: bool = False,
    **_params: object,
) -> dict[str, torch.Tensor]:
    x = xt if tile_packed else x
    if features % group:
        raise ValueError(f"features {features} is not a multiple of group {group}")
    c = exp2_scale / math.log2(math.e)
    p = torch.softmax((x * c).reshape(rows, features // group, group), dim=-1)
    return {"yt" if tile_packed else "y": p.reshape(rows, features) / mix_keep + mix_floor}
