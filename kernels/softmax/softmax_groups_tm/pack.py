"""softmax_groups_tm's row layout, loaded by path (``pack = "group_tiles"``).

xt and yt (``tile_packed``: G does not divide 128) are ``[rows, features]``,
contiguous groups of ``group`` features.
In XMEM each row is ``ct = ceil(features / (n group))`` tiles of 128 lanes, n
= 128 // group whole groups a tile: tile t's lanes 0 .. n group - 1 hold groups
n t .. n t + n - 1, so no group straddles a tile. (Group dividing 128: n group
= 128, the row-major layout of x / y, which need no transform.) The lanes past n group (and past the last group)
are padding: written zero on input, and on output the kernel's own values,
which ``from_rows`` drops (they are no part of the result).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
Array = Any


class GroupTiles:
    """``[rows, features]`` as ``rows * ct`` tiles of n whole groups."""

    @staticmethod
    def _geometry(shape: tuple[int, ...], plan: Any) -> tuple[int, int, int, int]:
        if len(shape) != 2:
            raise ValueError(f"group_tiles lays out [rows, features], not {tuple(shape)}")
        rows, features = (int(v) for v in shape)
        used = (LANES // int(plan.params["group"])) * int(plan.params["group"])
        return rows, features, used, -(-features // used)

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        rows, _, _, ct = self._geometry(shape, plan)
        return rows * ct

    def to_rows(self, a: Array, plan: Any) -> Array:
        rows, features, used, ct = self._geometry(a.shape, plan)
        flat = np.zeros((rows, ct * used), dtype=np.float64)
        flat[:, :features] = np.asarray(a, dtype=np.float64)
        out = np.zeros((rows, ct, LANES), dtype=np.float64)
        out[:, :, :used] = flat.reshape(rows, ct, used)
        return out.reshape(rows * ct, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        rows, features, used, ct = self._geometry(shape, plan)
        tiles = np.asarray(r, dtype=np.float64).reshape(rows, ct, LANES)
        return tiles[:, :, :used].reshape(rows, ct * used)[:, :features]


group_tiles = GroupTiles()
