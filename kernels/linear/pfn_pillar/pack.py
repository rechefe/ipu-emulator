"""pfn_pillar's weight and pillar-stats layouts, loaded by path (``pack =
"pfn_weights"``, ``pack = "pfn_stats"``).

``wb`` = ``[W | b]`` (``(cout, 10)``: torch's Linear weight over the 9
PointPillars features x y z r xc yc zc xp yp, BN folded, and the bias as the
last column). With the host giving x and y relative to the pillar centre
(u = x - cx, v = y - cy) and m the pillar's point mean, the features are
linear in (u, v, z, r) plus a per-pillar constant:

    W f + b = W' [u v z r] + c,  c = b + Wc s,  s = (cx, cx - mx, cy, cy - my, mz)
    W' = [W0 + W4 + W7, W1 + W5 + W8, W2 + W6, W3],  Wc = [W0, W4, W1, W5, -W6]

Six rows: rows 0, 1 hold W' as the 256 MULT scalars (element 4 o + k), rows
2 .. 5 the eight 64-element R_CYCLIC segments of phase A: Wc0 .. Wc4, b, a
segment of ones (the padding floor's -BIG), zeros. ``from_rows`` inverts it,
so the reference sees the [W | b] the rounded rows encode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
SEG = 64
Array = Any


BIG = 1e30
ST = 16  # elements of a stats row


class PfnWeights:
    """``(cout, 10)`` ``[W | b]`` as W' scalars (2 rows) and phase A's segments (4 rows)."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        _dims(shape)
        return 6

    def to_rows(self, a: Array, plan: object) -> Array:
        cout = _dims(a.shape)
        w = np.asarray(a, dtype=np.float64)
        wp = np.stack(
            [w[:, 0] + w[:, 4] + w[:, 7], w[:, 1] + w[:, 5] + w[:, 8], w[:, 2] + w[:, 6], w[:, 3]],
            axis=1,
        )
        wc = [w[:, 0], w[:, 4], w[:, 1], w[:, 5], -w[:, 6], w[:, 9]]
        out = np.zeros((6, LANES), dtype=np.float64)
        out[:2].reshape(-1)[: 4 * cout] = wp.reshape(-1)
        seg = out[2:].reshape(8, SEG)
        for k, col in enumerate(wc):
            seg[k, :cout] = col
        seg[6] = 1.0
        return out

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cout = _dims(shape)
        r = np.asarray(r, dtype=np.float64).reshape(6, LANES)
        wp = r[:2].reshape(-1)[: 4 * cout].reshape(cout, 4)
        seg = r[2:].reshape(8, SEG)[:, :cout]
        w = np.zeros((cout, 10), dtype=np.float64)
        w[:, 0], w[:, 4], w[:, 1], w[:, 5], w[:, 6], w[:, 9] = (
            seg[0],
            seg[1],
            seg[2],
            seg[3],
            -seg[4],
            seg[5],
        )
        w[:, 3] = wp[:, 3]
        w[:, 2] = wp[:, 2] - w[:, 6]
        w[:, 7] = wp[:, 0] - w[:, 0] - w[:, 4]
        w[:, 8] = wp[:, 1] - w[:, 1] - w[:, 5]
        return w


def _dims(shape: tuple[int, ...]) -> int:
    if len(shape) != 2 or shape[1] != 10 or not 1 <= shape[0] <= SEG:
        raise ValueError(f"pfn_weights lays out (cout <= 64, 10), not {tuple(shape)}")
    return int(shape[0])


pfn_weights = PfnWeights()


class PfnStats:
    """``st`` ``(pillars, 6)``, per pillar what the host's voxelization has:
    the centre (cx, cy), the mean of its points (mx, my, mz) and its point
    count n. One row a pillar, the 16 elements phase A reads: s = (cx, cx -
    mx, cy, cy - my, mz), 1, -s, -BIG if the pillar is full (n >= max_points:
    no zero padding enters the max) else 0, n, then zeros."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        return _pillars(shape)

    def to_rows(self, a: Array, plan: object) -> Array:
        pillars = _pillars(a.shape)
        max_points = plan.params["max_points"]  # type: ignore[attr-defined]
        st = np.asarray(a, dtype=np.float64)
        cx, cy, mx, my, mz, n = st.T
        s = np.stack([cx, cx - mx, cy, cy - my, mz], axis=1)
        out = np.zeros((pillars, LANES), dtype=np.float64)
        out[:, 0:5], out[:, 5], out[:, 6:11] = s, 1.0, -s
        out[:, 11] = np.where(n >= max_points, -BIG, 0.0)
        out[:, 12] = n
        return out

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        pillars = _pillars(shape)
        r = np.asarray(r, dtype=np.float64).reshape(pillars, LANES)
        cx, cy = r[:, 0], r[:, 2]
        return np.stack([cx, cy, cx - r[:, 1], cy - r[:, 3], r[:, 4], r[:, 12]], axis=1)


def _pillars(shape: tuple[int, ...]) -> int:
    if len(shape) != 2 or shape[1] != 6:
        raise ValueError(f"pfn_stats lays out (pillars, 6), not {tuple(shape)}")
    return int(shape[0])


pfn_stats = PfnStats()
