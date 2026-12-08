"""softmax_groups_tm's golden: softmax over contiguous groups of `group`
features, then the unimix (DreamerV3 ``(1 - u) * softmax + u / G``).

G dividing 128: x / y are [rows, features]. Otherwise tile-packed [rows,
ct * 128]: tile t's lanes 0 .. n G - 1 hold groups n t .. n t + n - 1 (n =
128 // G); the lanes past n G are the kernel's own (pinned here: floor on
the AGG path, 1 / keep + floor on the SEG path, each lane a group of one)."""

from __future__ import annotations

import math

import numpy as np
import torch

LANES = 128


def pack(x, group: int):
    """[rows, features] -> the kernel's layout (zero-filled)."""
    if LANES % group == 0:
        return x
    n = LANES // group
    rows, features = x.shape
    ct = -(-features // (n * group))
    out = np.zeros((rows, ct, LANES), dtype=np.asarray(x).dtype)
    flat = np.zeros((rows, ct * n * group), dtype=out.dtype)
    flat[:, :features] = np.asarray(x)
    out[:, :, : n * group] = flat.reshape(rows, ct, n * group)
    return out.reshape(rows, ct * LANES)


def unpack(x, group: int, features: int):
    """The kernel's layout -> [rows, features]."""
    if LANES % group == 0:
        return x[:, :features]
    n = LANES // group
    rows = x.shape[0]
    return x.reshape(rows, -1, LANES)[:, :, : n * group].reshape(rows, -1)[:, :features]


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
    c = exp2_scale / math.log2(math.e)
    if LANES % group == 0:
        t = x * c
        p = torch.softmax(t.reshape(rows, features // group, group), dim=-1).reshape(rows, features)
        return {"y": p / mix_keep + mix_floor}
    n = LANES // group
    tiles = x.reshape(rows, -1, LANES)
    groups = tiles[:, :, : n * group].reshape(rows, -1, n, group) * c  # whole groups, zero-filled
    p = torch.softmax(groups, dim=-1) / mix_keep + mix_floor
    pad = mix_floor if group >= 17 else 1.0 / mix_keep + mix_floor
    y = torch.full_like(tiles, pad)
    y[:, :, : n * group] = p.reshape(rows, -1, n * group)
    return {"y": y.reshape(rows, -1)}
