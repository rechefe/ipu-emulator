"""The prototype's FP32 operations (ADR 0008, N-1): RNE, subnormals kept, the NaN rule.

Expected values are hand-written bit patterns; the random cross-check uses
numpy's float32 arithmetic (the host's IEEE unit) for non-NaN operands.
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_isa import fp32

ONE = 0x3F800000
TWO_M24 = 0x33800000  # 2^-24, half an ulp of 1
ONE_PLUS_ULP = 0x3F800001
POS_INF, NEG_INF = 0x7F800000, 0xFF800000
MAX = 0x7F7FFFFF


@pytest.mark.parametrize(
    ("op", "a", "b", "result"),
    [
        (fp32.add, ONE, TWO_M24, ONE),  # a tie: to the even 1.0
        (fp32.add, ONE_PLUS_ULP, TWO_M24, 0x3F800002),  # a tie: to the even 1 + 2^-22
        (fp32.add, 0x00000001, 0x00000001, 0x00000002),  # subnormals kept
        (fp32.add, 0x00800000, 0x80400000, 0x00400000),  # a subnormal result kept
        (fp32.add, MAX, MAX, POS_INF),  # overflow
        (fp32.add, 0x80000000, 0x80000000, 0x80000000),  # -0 + -0 = -0
        (fp32.add, 0x80000000, 0x00000000, 0x00000000),  # -0 + +0 = +0
        (fp32.sub, ONE, ONE, 0x00000000),
        (fp32.mul, 0x1A000000, 0x1A000000, 0x00000000),  # 2^-75 squared: 2^-150, a tie to 0
        (fp32.mul, 0x1A000000, 0x1A400000, 0x00000001),  # 1.5 * 2^-150 rounds up to 2^-149
        (fp32.mul, 0x00000000, POS_INF, fp32.DEFAULT_NAN),  # 0 * inf
        (fp32.add, POS_INF, NEG_INF, fp32.DEFAULT_NAN),  # inf + -inf
        (fp32.sub, POS_INF, POS_INF, fp32.DEFAULT_NAN),  # inf - inf
        (fp32.add, 0x7F800001, 0x7FC00002, 0x7FC00001),  # a's NaN wins, quietened
        (fp32.mul, ONE, 0xFF800005, 0xFFC00005),  # b's NaN, quietened
        (fp32.sub, POS_INF, 0x7FC12345, 0x7FC12345),  # a NaN b beats an infinite a
    ],
)
def test_hand_table(op, a, b, result):
    assert op(a, b) == result


@pytest.mark.parametrize(
    ("bits", "power", "result"),
    [
        (ONE, -127, 0x00400000),  # 2^-127: exact, subnormal
        (ONE, -150, 0x00000000),  # 2^-150: a tie to 0
        (0x3FC00000, -150, 0x00000001),  # 1.5 * 2^-150 rounds up
        (ONE, 128, POS_INF),
        (0xBF800000, 3, 0xC1000000),  # -8
        (0x80000000, 5, 0x80000000),  # -0 keeps its sign
        (0x7FC00007, -3, 0x7FC00007),  # a NaN is kept
    ],
)
def test_scale(bits, power, result):
    assert fp32.scale(bits, power) == result


def test_matches_the_host_float32_unit_on_random_operands():
    rng = np.random.default_rng(8)
    a = rng.integers(0, 2**32, 4000, dtype=np.uint64).astype(np.uint32)
    b = rng.integers(0, 2**32, 4000, dtype=np.uint64).astype(np.uint32)
    fa, fb = a.view(np.float32), b.view(np.float32)
    with np.errstate(all="ignore"):
        sums, products = fa + fb, fa * fb
    operands_ok = ~(np.isnan(fa) | np.isnan(fb))
    for i in np.flatnonzero(operands_ok & ~np.isnan(sums)):
        assert fp32.add(int(a[i]), int(b[i])) == int(sums.view(np.uint32)[i])
    for i in np.flatnonzero(operands_ok & ~np.isnan(products)):
        assert fp32.mul(int(a[i]), int(b[i])) == int(products.view(np.uint32)[i])
