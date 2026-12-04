"""FP32 addition over lanes, with the prototype's NaN rule, and the AGG.SUM tree.

``ARCH-stage-acc.md``, "Prototype amendment: FP32 arithmetic and the AGG
trees" (ADR 0008, N-1): one IEEE binary32 addition, round to nearest even,
subnormals kept; a NaN first operand wins, then a NaN second operand, both
quietened; an invalid ``inf + -inf`` gives ``0xFFC00000``. ``ipu_isa.fp32``
is the same rule for one pair of bit patterns; this is its numpy form for a
row of lanes, which the ``AGG.SUM`` tree needs.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

from ipu_isa.fp32 import DEFAULT_NAN, QUIET_BIT

Fp32Lanes = npt.NDArray[np.float32]

_QUIET: Final = np.uint32(QUIET_BIT)
_DEFAULT_NAN: Final = np.uint32(DEFAULT_NAN)


def add(a: Fp32Lanes, b: Fp32Lanes) -> tuple[Fp32Lanes, bool]:
    """``a + b`` per lane, and whether a lane overflowed.

    Args:
        a: The first operands (float32); a NaN here wins.
        b: The second operands (float32), the same shape.

    Returns:
        The float32 sums, and whether any lane had two finite operands and an
        infinite sum (``ACC_OVERFLOW``).
    """
    with np.errstate(all="ignore"):
        total = np.add(a, b, dtype=np.float32)
    nan = np.isnan(total)
    finite = np.isfinite(total)
    overflow = bool(np.any(~finite & ~nan & np.isfinite(a) & np.isfinite(b)))
    if not nan.any():
        return total, overflow
    a_bits, b_bits = a.view(np.uint32), b.view(np.uint32)
    fixed = np.where(
        np.isnan(a),
        a_bits | _QUIET,
        np.where(np.isnan(b), b_bits | _QUIET, _DEFAULT_NAN),
    ).astype(np.uint32)
    bits = np.where(nan, fixed, total.view(np.uint32)).astype(np.uint32)
    return bits.view(np.float32), overflow


def tree_sum(leaves: Fp32Lanes) -> tuple[np.float32, bool]:
    """The pairwise tree of ``AGG.SUM``: level ``k`` adds pairs ``(2j, 2j+1)``.

    Args:
        leaves: A power-of-two count of float32 leaves (128 for ``AGG.SUM``).

    Returns:
        The root, with ``-0.0`` made ``+0.0``, and whether any of the adds
        overflowed.
    """
    level = np.ascontiguousarray(leaves, dtype=np.float32)
    overflow = False
    while level.size > 1:
        level, over = add(level[0::2], level[1::2])
        overflow |= over
    root = level[0]
    if root == 0.0:  # -0.0 -> +0.0: add(+0.0, T), the emulator's +0.0 seed
        root = np.float32(0.0)
    return root, overflow
