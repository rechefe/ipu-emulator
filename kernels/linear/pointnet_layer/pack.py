"""pointnet_layer's two parameter layouts, loaded by path (``pack = "..."``).

``ln_centred_weights`` lays out ``wb`` = ``[W | b]`` (``(cout, cin + 1)``,
torch's Linear weight with its bias as the last column) as two 128-lane rows
per output channel o, the 256 elements the MULT stage holds in R0 and R1:

    element 0         b[o]  - mean_o b
    element 1 + i     W[o, i] - mean_o W[:, i]      (i < cin)
    the rest          0

Centring every column over the output channels is what makes the kernel's
LayerNorm one pass cheaper: LayerNorm over the output channels subtracts the
per-point mean, and mean_o (W x + b) = (mean_o W) x + mean_o b, so the
centred weights give z - mean_o z directly (in float64, before the rounding
to FP32), and the variance is a plain mean of squares with no cancellation.
LayerNorm is blind to that shift, so the centred tensor is the same layer:
``from_rows`` gives the centred ``[W | b]`` back, which is what the
reference sees (inputs are held through the pack).

``gamma_beta_pairs`` lays out ``gb`` = ``[gamma; beta]`` (``(2, cout)``) as
one row per 64 output channels: lane j = gamma[64k + j], lane 64 + j =
beta[64k + j], so one R0 load serves both per-channel scalars of a block.
"""

from __future__ import annotations

from typing import Any

import numpy as np

LANES = 128
HALF = 64

Array = Any


class LnCentredWeights:
    """``(cout, cin + 1)`` ``[W | b]`` as 2 rows per output channel, centred over it."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        """``2 * cout`` rows."""
        cout, _ = _dims(shape)
        return 2 * cout

    def to_rows(self, a: Array, plan: object) -> Array:
        cout, cin = _dims(a.shape)
        a = np.asarray(a, dtype=np.float64)
        centred = a - a.mean(axis=0, keepdims=True)
        out = np.zeros((cout, 2 * LANES), dtype=np.float64)
        out[:, 0] = centred[:, cin]
        out[:, 1 : cin + 1] = centred[:, :cin]
        return out.reshape(-1, LANES)

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cout, cin = _dims(shape)
        flat = np.asarray(r, dtype=np.float64).reshape(cout, 2 * LANES)
        a = np.zeros((cout, cin + 1), dtype=np.float64)
        a[:, :cin] = flat[:, 1 : cin + 1]
        a[:, cin] = flat[:, 0]
        return a


class GammaBetaPairs:
    """``(2, cout)`` ``[gamma; beta]`` as one row per 64 channels, gamma then beta."""

    def rows(self, shape: tuple[int, ...], plan: object = None) -> int:
        """``ceil(cout / 64)`` rows."""
        return -(-_pair_dims(shape) // HALF)

    def to_rows(self, a: Array, plan: object) -> Array:
        cout = _pair_dims(a.shape)
        blocks = -(-cout // HALF)
        padded = np.zeros((2, blocks * HALF), dtype=np.float64)
        padded[:, :cout] = a
        return np.concatenate(
            [padded[0].reshape(blocks, HALF), padded[1].reshape(blocks, HALF)], axis=1
        )

    def from_rows(self, r: Array, plan: object, shape: tuple[int, ...]) -> Array:
        cout = _pair_dims(shape)
        grid = np.asarray(r, dtype=np.float64).reshape(-1, LANES)
        return np.stack([grid[:, :HALF].reshape(-1), grid[:, HALF:].reshape(-1)])[:, :cout]


def _dims(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 2 or not 2 <= shape[1] <= 2 * LANES:
        raise ValueError(
            f"ln_centred_weights lays out (cout, cin + 1) with cin + 1 <= 256, not {tuple(shape)}"
        )
    return int(shape[0]), int(shape[1]) - 1


def _pair_dims(shape: tuple[int, ...]) -> int:
    if len(shape) != 2 or shape[0] != 2:
        raise ValueError(f"gamma_beta_pairs lays out (2, cout), not {tuple(shape)}")
    return int(shape[1])


ln_centred_weights = LnCentredWeights()
gamma_beta_pairs = GammaBetaPairs()
