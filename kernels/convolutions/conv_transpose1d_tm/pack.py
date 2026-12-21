"""conv_transpose1d_tm's weight layout (``pack = "conv_transpose1d_tm_weights"``).

The torch ``ConvTranspose1d(cin, cout, 4, stride=2, padding=1)`` weight
``w[cin, cout, 4]`` split by output parity: even output steps take taps
(W3, W1) against (x[m-1], x[m]), odd ones (W2, W0) against (x[m], x[m+1]).
One 128-lane row per (parity ``p``, output tile ``ot``, tap ``kk`` in x order,
input channel ``i``), output channel ``o`` in lane ``o % 128``:

    row ((p * ct_out + ot) * 2 + kk) * cin + i,  lane j  =  w[i, ot*128 + j, KMAP[p][kk]]

zero past ``cout``. Loaded by path from this kernel's folder.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ipu_isa.geometry import LANES

Array = Any

#: The torch tap of (parity, kk): even (W3, W1), odd (W2, W0).
KMAP = ((3, 1), (2, 0))
_ORDER = [KMAP[p][kk] for p in range(2) for kk in range(2)]  # [3, 1, 2, 0]


def _tiles(n: int) -> int:
    return -(-n // LANES)


def _dims(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 3 or int(shape[2]) != 4:
        raise ValueError(f"conv_transpose1d_tm_weights lays out (cin, cout, 4), not {tuple(shape)}")
    return int(shape[0]), int(shape[1])


class ConvTranspose1dTmWeights:
    """``(cin, cout, 4)`` as rows ``(p, ot, kk, i)``, the output channels in lanes."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        """``2 * ceil(cout / 128) * 2 * cin`` rows."""
        cin, cout = _dims(shape)
        return 4 * _tiles(cout) * cin

    def to_rows(self, a: Array, plan: object) -> Array:
        cin, cout = _dims(a.shape)
        ct = _tiles(cout)
        padded = np.zeros((cin, ct * LANES, 4), dtype=np.float64)
        padded[:, :cout] = a
        split = padded[:, :, _ORDER].reshape(cin, ct, LANES, 2, 2)  # (i, ot, j, p, kk)
        return split.transpose(3, 1, 4, 0, 2).reshape(-1, LANES)

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cin, cout = _dims(shape)
        ct = _tiles(cout)
        split = np.asarray(r).reshape(2, ct, 2, cin, LANES).transpose(3, 1, 4, 0, 2)
        out = np.zeros((cin, ct * LANES, 4))
        out[:, :, _ORDER] = split.reshape(cin, ct * LANES, 4)
        return out[:, :cout]


conv_transpose1d_tm_weights = ConvTranspose1dTmWeights()
