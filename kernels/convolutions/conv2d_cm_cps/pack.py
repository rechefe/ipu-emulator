"""conv2d_cm_cps's packs, loaded by path.

``x [2 cin, h, w]``, ``y [2 cout, h, w]`` (``cm_plane``, pwconv2d_cm's at pad
1): the column-phase split of an image [c, h, 2 w] (``split``): plane p c + j
holds channel j's columns 2 m + p, so pixel (i, 2 m + p) is element
``(i + 1) P + 1 + m`` of plane p c + j, ``P = w + 1``, the rings zero. ``m``
(``mask_bits``): dwconv2d_cm's R_MASK rows of one plane (every plane shares
it).

``wb [cout, 9 cin + 1]`` (``cps_weights``): two rows (R0, R1) a (phase, o,
chunk), phase-major; chunk 0 holds the first ``cin - 28 (nch - 1)`` channels,
the others 28. A chunk of n channels ends at lane 252: channel j's tap T at
lane ``253 - 9 (n - j) + T`` (T in the phase's program order, ``TAPS[p]``),
the bias at lane ``252 - 9 n`` of chunk 0 (conv2d_cm_s1's lanes).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

LANES = 128
CHUNK = 28
#: (dh, dw) of each phase's taps T0..T8 (conv2d_cm_cps.asm, TAP ORDER)
TAPS = (
    ((2, 2), (2, 0), (1, 0), (1, 2), (0, 0), (0, 2), (0, 1), (1, 1), (2, 1)),
    ((1, 0), (0, 0), (0, 2), (1, 2), (2, 0), (2, 2), (0, 1), (1, 1), (2, 1)),
)

_spec = importlib.util.spec_from_file_location(
    "conv2d_cm_cps_dw_pack", Path(__file__).parent.parent / "dwconv2d_cm" / "pack.py"
)
_PACK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_PACK)

Array = Any


cm_plane = _PACK.cm_plane
mask_bits = _PACK.mask_bits
geometry = _PACK.geometry
pixel_index = _PACK.pixel_index


def split(a: Array) -> Array:
    """An image [c, h, 2 w] -> [2 c, h, w]: the even columns' channels, then the odd."""
    a = np.asarray(a)
    return np.concatenate([a[:, :, 0::2], a[:, :, 1::2]], axis=0)


def merge(s: Array) -> Array:
    """split's inverse."""
    s = np.asarray(s)
    c = s.shape[0] // 2
    out = np.zeros((c, s.shape[1], 2 * s.shape[2]), dtype=s.dtype)
    out[:, :, 0::2], out[:, :, 1::2] = s[:c], s[c:]
    return out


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


class CpsWeights:
    """``wb`` as two rows a (phase, o, chunk)."""

    def rows(self, shape: tuple[int, ...], plan: Any) -> int:
        return 2 * int(shape[0]) * 2 * len(chunks(int(plan.params["cin"])))

    def to_rows(self, a: Array, plan: Any) -> Array:
        cin = int(plan.params["cin"])
        a = np.asarray(a, dtype=np.float64)
        cout = a.shape[0]
        w = a[:, :-1].reshape(cout, cin, 3, 3)
        ch = chunks(cin)
        out = np.zeros((2, cout, len(ch), 2 * LANES))
        for p in range(2):
            for k, rng in enumerate(ch):
                for j, c in enumerate(rng):
                    for t, (dh, dw) in enumerate(TAPS[p]):
                        out[p, :, k, lane(len(rng), j, t)] = w[:, c, dh, dw]
            out[p, :, 0, 252 - 9 * len(ch[0])] = a[:, -1]
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: Any, shape: tuple[int, ...]) -> Array:
        cin = int(plan.params["cin"])
        cout = int(shape[0])
        ch = chunks(cin)
        rows = np.asarray(r).reshape(2, cout, len(ch), 2 * LANES)[0]
        w = np.zeros((cout, cin, 3, 3))
        for k, rng in enumerate(ch):
            for j, c in enumerate(rng):
                for t, (dh, dw) in enumerate(TAPS[0]):
                    w[:, c, dh, dw] = rows[:, k, lane(len(rng), j, t)]
        b = rows[:, 0, 252 - 9 * len(ch[0])]
        return np.concatenate([w.reshape(cout, -1), b[:, None]], axis=1)


cps_weights = CpsWeights()
