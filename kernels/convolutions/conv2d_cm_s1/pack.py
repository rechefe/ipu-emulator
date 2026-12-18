"""conv2d_cm_s1's packs, loaded by path.

``x``, ``y [c, h, w]`` (``cm_plane``): dwconv2d_cm's (pwconv2d_cm's) cm plane
at pad 1: channel ``c`` is nb rows, pixel (i, j) at (i + 1) P + 1 + j, P =
w + 1, the ring zero. ``m`` (``mask_bits``): dwconv2d_cm's R_MASK rows (slot
0 = the block's pixels; row nb = row 0).

``wb [cout, 9 cin + 1]`` (``s1_weights``): two rows (R0, R1) a (o, chunk);
chunk 0 holds the first ``cin - 28 (nch - 1)`` channels, the others 28. A
chunk of n channels ends at lane 252: channel j's tap T at lane
253 - 9 (n - j) + T (T in the program's order, ``TAPS``), the bias at lane
252 - 9 n of chunk 0 (the lane the program's weight index starts at).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128
CHUNK = 28
#: (dh, dw) of the program's taps T0..T8: element offsets P - 1, P, P + 1, 1,
#: 0, -1, -P + 1, -P, -P - 1
TAPS = ((2, 0), (2, 1), (2, 2), (1, 2), (1, 1), (1, 0), (0, 2), (0, 1), (0, 0))

_spec = importlib.util.spec_from_file_location(
    "dwconv2d_cm_pack", Path(__file__).parent.parent / "dwconv2d_cm" / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)

Array = Any

cm_plane = _PACK.cm_plane
mask_bits = _PACK.mask_bits
geometry = _PACK.geometry
pixel_index = _PACK.pixel_index


def chunks(cin: int) -> list[range]:
    """The weight chunks' channel ranges: the remainder first, then 28s."""
    nch = -(-cin // CHUNK)
    first = cin - CHUNK * (nch - 1)
    return [range(0, first)] + [
        range(first + CHUNK * k, first + CHUNK * (k + 1)) for k in range(nch - 1)
    ]


def lane(n: int, j: int, t: int) -> int:
    """Channel j's tap t in a chunk of n channels."""
    return 253 - 9 * (n - j) + t


class S1Weights:
    """``wb`` as two rows a (o, chunk)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return int(shape[0]) * 2 * len(chunks(int(plan.params["cin"])))

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin = int(plan.params["cin"])
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        w = a[:, :-1].reshape(cout, cin, 3, 3)
        ch = chunks(cin)
        out = np.zeros((cout, len(ch), 2 * LANES))
        for k, rng in enumerate(ch):
            for j, c in enumerate(rng):
                for t, (dh, dw) in enumerate(TAPS):
                    out[:, k, lane(len(rng), j, t)] = w[:, c, dh, dw]
        out[:, 0, 252 - 9 * len(ch[0])] = a[:, -1]
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin = int(plan.params["cin"])
        cout = int(shape[0])
        ch = chunks(cin)
        rows = np.asarray(r).reshape(cout, len(ch), 2 * LANES)
        w = np.zeros((cout, cin, 3, 3))
        for k, rng in enumerate(ch):
            for j, c in enumerate(rng):
                for t, (dh, dw) in enumerate(TAPS):
                    w[:, c, dh, dw] = rows[:, k, lane(len(rng), j, t)]
        b = rows[:, 0, 252 - 9 * len(ch[0])]
        return np.concatenate([w.reshape(cout, -1), b[:, None]], axis=1)


s1_weights = S1Weights()
