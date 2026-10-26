"""The AaQ LUT evaluator (ADR 0008; ``ARCH-stage-aaq-str.md``, the prototype amendment).

Expected values are hand-written bit patterns (worked out in the comments),
exact identities of an identity table, entry points of the table computed
here, or accuracy bounds against ``math``.
"""

from __future__ import annotations

import math
import struct

import pytest

from ipu_isa import lut_eval
from ipu_isa.errors import IsaValueError
from ipu_isa.lut import (
    TABLE_BITS,
    OutOfRange,
    default_image,
    image_rows,
    load_segment,
    lut_image,
    segment_payload,
)


def _load(rows) -> lut_eval.Lut:
    """The LUT five LD.LUT loads of *rows* leave."""
    table, meta = 0, 0
    for addr, row in enumerate(rows):
        table, new_meta = load_segment(table, addr, segment_payload(row))
        meta = new_meta if new_meta is not None else meta
    return lut_eval.Lut.from_image(table | (meta << TABLE_BITS))


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _value(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


RECIPROCAL = _load(default_image("reciprocal"))
RSQRT = _load(default_image("rsqrt"))
EXP2 = _load(default_image("exp2"))
GELU = _load(default_image("gelu"))


# --- the fixed-range functions ------------------------------------------------
#
# Each reads one entry, E[floor(u)], and scales it by a power of two; there is
# no interpolation. Entry values are the encoded table values (top 17 bits of
# the FP32 pattern, rounded half up), worked out by hand in the comments.


@pytest.mark.parametrize(
    ("fn", "lut", "x", "result"),
    [
        # i = 0: E[0] = 1, then the scale.
        (lut_eval.reciprocal, RECIPROCAL, 0x3F800000, 0x3F800000),
        (lut_eval.reciprocal, RECIPROCAL, 0x41000000, 0x3E000000),  # 1/8
        (lut_eval.reciprocal, RECIPROCAL, 0xC1000000, 0xBE000000),  # the sign
        # x = 2 - 2^-23: f = 1 - 2^-23, i = 255, E[255] = 256/511 to 17 bits.
        (lut_eval.reciprocal, RECIPROCAL, 0x3FFFFFFF, 0x3F008000),
        # x = 1 + 77.5/256, half way to the next entry: still E[77] =
        # 1/1.30078125 to 17 bits, the entry below.
        (lut_eval.reciprocal, RECIPROCAL, 0x3FA6C000, 0x3F450000),
        # A subnormal input is normalized: 1.5 * 2^-128 gives E[128] (2/3 to
        # 17 bits, 0x3F2A8000) times 2^128.
        (lut_eval.reciprocal, RECIPROCAL, 0x00300000, 0x7F2A8000),
        # 2^127 -> 2^-127, a subnormal result, exact.
        (lut_eval.reciprocal, RECIPROCAL, 0x7F000000, 0x00400000),
        # rsqrt: x = 2 - 2^-23 (e = 0, q = 0): i = 127, E[127] =
        # 1/sqrt(1 + 127/128) to 17 bits.
        (lut_eval.rsqrt, RSQRT, 0x3FFFFFFF, 0x3F358000),
        # x = 4 - 2^-22 (e = 1, q = 1, m = 0): i = 128 + 127, E[255] =
        # 1/sqrt(2 + 127/64) to 17 bits.
        (lut_eval.rsqrt, RSQRT, 0x407FFFFF, 0x3F008000),
        (lut_eval.rsqrt, RSQRT, 0x3E800000, 0x40000000),  # 1/4: e = -2, m = -1, q = 0
        (lut_eval.rsqrt, RSQRT, 0x3F000000, 0x3FB50000),  # 1/2: e = -1, m = -1, q = 1
        (lut_eval.rsqrt, RSQRT, 0x00000001, 0x64B50000),  # 2^-149: m = -75, q = 1, E[128] * 2^75
        # exp2: x = -(1 - 2^-24): h = 1 - 2^-24, i = 255, E[255] = 2^(-255/256)
        # to 17 bits.
        (lut_eval.exp2, EXP2, 0xBF7FFFFF, 0x3F008000),
        (lut_eval.exp2, EXP2, 0x80000000, 0x3F800000),  # -0: 1
        (lut_eval.exp2, EXP2, 0xBB800000, 0x3F7F8000),  # -1/256: i = 1, E[1]
        (lut_eval.exp2, EXP2, 0xBB000000, 0x3F800000),  # -1/512: i = 0, E[0] = 1
        (lut_eval.exp2, EXP2, 0xC2FC0000, 0x00800000),  # -126: 2^-126
        (lut_eval.exp2, EXP2, 0xC3150000, 0x00000001),  # -149
        (lut_eval.exp2, EXP2, 0xC3158000, 0x00000001),  # -149.5: 0.707 * 2^-149 rounds up
        (lut_eval.exp2, EXP2, 0xC3160000, 0x00000000),  # -150: 2^-150, a tie to 0
        (lut_eval.exp2, EXP2, 0xC47A0000, 0x00000000),  # -1000
    ],
)
def test_fixed_range_hand_values(fn, lut, x, result):
    assert fn(x, lut) == result


@pytest.mark.parametrize(
    ("fn", "lut", "exact"),
    [
        (lut_eval.reciprocal, RECIPROCAL, lambda x: 1.0 / x),
        (lut_eval.rsqrt, RSQRT, lambda x: 1.0 / math.sqrt(x)),
    ],
)
def test_range_reduction_keeps_the_table_accuracy_over_every_exponent(fn, lut, exact):
    """The same mantissas at exponents -149 to 127 (subnormal inputs too): the
    result is within 2^-7 (one table interval plus the 17-bit entry) of the
    exact value wherever it is normal."""
    for exponent in range(-149, 128, 7):
        for mantissa in (1.0, 1.1, 1.5, 1.999):
            x = _value(_bits(math.ldexp(mantissa, exponent)))
            if x == 0.0:
                continue
            want = exact(x)
            if not 2.0**-126 <= want < 2.0**127:
                continue
            got = _value(fn(_bits(x), lut))
            assert abs(got - want) <= 2.0**-7 * want, (x, got, want)


def test_exp2_keeps_the_table_accuracy_over_its_range():
    for k in range(0, 126 * 64):
        x = -k / 64 - 1 / 3
        x = _value(_bits(x))
        want = 2.0**x
        got = _value(lut_eval.exp2(_bits(x), EXP2))
        assert abs(got - want) <= 2.0**-7 * want, (x, got, want)


def test_a_positive_exp2_input_overflows_by_the_formula():
    assert lut_eval.exp2(_bits(200.0), EXP2) == 0x7F800000


# --- generic ---------------------------------------------------------------


def _identity(range_mode: int, range_exp: int = 3, **out) -> lut_eval.Lut:
    return _load(lut_image(lambda x: x, range_mode, range_exp, OutOfRange(**out)))


V1, V2, V3 = _identity(0), _identity(1), _identity(2)


@pytest.mark.parametrize("lut", [V1, V3], ids=["v1", "v3"])
def test_an_identity_table_returns_the_entry_at_or_below_on_the_positive_side(lut):
    """Entries k/32 (v1) or k/16 (v3) are exact in 17 bits: the result is x
    truncated to the interval."""
    interval = 8 / (256 if lut is V1 else 128)
    for x in (0.0, 0.015625, 0.0201, 1.0, 3.14159, 7.5, 7.99):
        x = _value(_bits(x))  # an FP32 input
        want = math.floor(x / interval) * interval
        assert _value(lut_eval.generic(_bits(x), lut)) == want, x


def test_v2_covers_the_negative_side_toward_zero():
    assert _value(lut_eval.generic(_bits(-1.5), V2)) == -1.5
    assert _value(lut_eval.generic(_bits(-1.51), V2)) == -1.5  # entry 48 = f(-48/32)
    assert _value(lut_eval.generic(_bits(0.0), V2)) == 0.0  # +0.0 is in range


def test_v3_negative_side_counts_down_from_entry_127():
    """Sign bit set: entry 127 - floor(|x| * 16) (R = 8), whose point is
    -floor(|x| * 16) / 16, entry 127 being f(-0)."""
    assert lut_eval.generic(_bits(-1 / 32), V3) == 0x80000000  # entry 127: f(-0)
    assert _value(lut_eval.generic(_bits(-3.0), V3)) == -3.0  # entry 79
    assert _value(lut_eval.generic(_bits(-3.03), V3)) == -3.0
    # Near -R: entry 0 = f(-R + R/128) = -7.9375.
    assert _value(lut_eval.generic(_bits(-7.99), V3)) == -7.9375


def test_minus_zero_is_in_range_for_v1_and_reads_entry_127_for_v3():
    assert lut_eval.generic(0x80000000, V1) == 0x00000000  # E[0] = f(0)
    assert lut_eval.generic(0x80000000, V3) == 0x80000000  # E[127] = f(-0) = -0
    assert lut_eval.generic(0x00000000, V3) == 0x00000000  # E[128] = f(+0)


@pytest.mark.parametrize(
    ("lut", "x"),
    [
        (V1, 8.0),  # x >= R
        (V1, -0.001),  # x < 0
        (V2, 0.001),  # x > 0
        (V2, -8.0),  # x <= -R
        (V3, 8.0),
        (V3, -8.0),
        (V3, math.inf),
        (V3, -math.inf),
    ],
)
def test_out_of_range_is_x_in_mode_0(lut, x):
    assert lut_eval.generic(_bits(x), lut) == _bits(x)


def test_out_of_range_is_the_constant_in_mode_1():
    lut = _identity(2, pos_mode=1, pos_c=1.0, neg_mode=1, neg_c=-2.0)
    assert lut_eval.generic(_bits(9.0), lut) == 0x3F800000
    assert lut_eval.generic(_bits(-math.inf), lut) == 0xC0000000


def test_a_nan_input_is_returned_quiet():
    assert lut_eval.generic(0x7F800011, V1) == 0x7FC00011


def test_range_mode_3_is_undefined():
    with pytest.raises(IsaValueError, match="range_mode 3"):
        lut_eval.generic(_bits(1.0), _load(image_rows([0] * 256, range_mode=3)))


def _gelu(x: float) -> float:
    return x * 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _top17(x: float) -> int:
    """The FP32 pattern of *x* kept to 17 bits, rounded half up."""
    return ((_bits(x) + (1 << 14)) >> 15) << 15


@pytest.mark.parametrize(
    ("x", "result"),
    [
        (1.0, 0x3F578000),  # entry 144 = gelu(1) to 17 bits
        (1.06, 0x3F578000),  # still entry 144, not between 144 and 145
        (1.0625, 0x3F690000),  # entry 145 = gelu(1.0625)
        (-0.5, 0xBE1E0000),  # entry 119 = gelu(-0.5)
        (-0.01, 0x80000000),  # entry 127 = gelu(-0)
    ],
)
def test_the_gelu_table_hand_values(x, result):
    assert lut_eval.generic(_bits(x), GELU) == result


def test_the_gelu_table_is_its_entry_points_in_range_and_its_limits_outside():
    for k in range(-999, 1000):
        x = _value(_bits(k / 125))
        j = math.floor(abs(x) * 16)  # interval 2 * 8/256 = 1/16
        point = (-j / 16 if j else -0.0) if x < 0 else j / 16
        assert lut_eval.generic(_bits(x), GELU) == _top17(_gelu(point)), x
    assert _value(lut_eval.generic(_bits(-8.0), GELU)) == 0.0
    assert _value(lut_eval.generic(_bits(8.0), GELU)) == 8.0
