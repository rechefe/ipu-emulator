"""The AaQ LUT evaluator (ADR 0008; ``ARCH-stage-aaq-str.md``, the prototype amendment).

Expected values are hand-written bit patterns (worked out in the comments),
exact identities of an identity table, or accuracy bounds against ``math``.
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


# --- the fixed-range functions at the table edges ---------------------------


@pytest.mark.parametrize(
    ("fn", "lut", "x", "result"),
    [
        # i = 0, t = 0: E[0] = 1, then the scale.
        (lut_eval.reciprocal, RECIPROCAL, 0x3F800000, 0x3F800000),
        (lut_eval.reciprocal, RECIPROCAL, 0x41000000, 0x3E000000),  # 1/8
        (lut_eval.reciprocal, RECIPROCAL, 0xC1000000, 0xBE000000),  # the sign
        # i = 255 with the 0.5 neighbour: x = 2 - 2^-23, t16 = 65534, E[255] =
        # 0x3F008000; y = E[255] - 65534 * 2^-25 = 0.5 + 2^-24, exact.
        (lut_eval.reciprocal, RECIPROCAL, 0x3FFFFFFF, 0x3F000001),
        # A subnormal input is normalized: 1.5 * 2^-128 gives E[128] (2/3 to
        # 17 bits, 0x3F2A8000) times 2^128.
        (lut_eval.reciprocal, RECIPROCAL, 0x00300000, 0x7F2A8000),
        # 2^127 -> 2^-127, a subnormal result, exact.
        (lut_eval.reciprocal, RECIPROCAL, 0x7F000000, 0x00400000),
        # rsqrt: i = 127 -> 128 (q = 0 half into the q = 1 half). x = 2 - 2^-23,
        # t16 = 65535, E[127] = 0x3F358000, E[128] = 0x3F350000: y = E[127] -
        # 65535 * 2^-25 is a tie between 0x3F350000 and 0x3F350001, to even.
        (lut_eval.rsqrt, RSQRT, 0x3FFFFFFF, 0x3F350000),
        # q = 1 at i = 255 with the 0.5 neighbour: x = 4 - 2^-22 (e = 1, q = 1,
        # m = 0), u = 128 - 2^-16: t16 = 65535, E[255] = 1/sqrt(3.984375) to 17
        # bits = 0x3F008000; y = 0.501953125 - 65535 * 2^-25 = 0.5 + 2^-25, a
        # tie to 0.5.
        (lut_eval.rsqrt, RSQRT, 0x407FFFFF, 0x3F000000),
        (lut_eval.rsqrt, RSQRT, 0x3E800000, 0x40000000),  # 1/4: e = -2, m = -1, q = 0
        (lut_eval.rsqrt, RSQRT, 0x3F000000, 0x3FB50000),  # 1/2: e = -1, m = -1, q = 1
        (lut_eval.rsqrt, RSQRT, 0x00000001, 0x64B50000),  # 2^-149: m = -75, q = 1, E[128] * 2^75
        # exp2 at i = 255: x = -(1 - 2^-24), t16 = 65535, E[255] = 0x3F008000;
        # y = 0.5 + 2^-25, a tie to 0.5.
        (lut_eval.exp2, EXP2, 0xBF7FFFFF, 0x3F000000),
        (lut_eval.exp2, EXP2, 0x80000000, 0x3F800000),  # -0: 1
        (lut_eval.exp2, EXP2, 0xBB800000, 0x3F7F8000),  # -1/256: i = 1, t = 0, E[1]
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
    result is within 2^-8 of the exact value wherever it is normal."""
    for exponent in range(-149, 128, 7):
        for mantissa in (1.0, 1.1, 1.5, 1.999):
            x = _value(_bits(math.ldexp(mantissa, exponent)))
            if x == 0.0:
                continue
            want = exact(x)
            if not 2.0**-126 <= want < 2.0**127:
                continue
            got = _value(fn(_bits(x), lut))
            assert abs(got - want) <= 2.0**-8 * want, (x, got, want)


def test_exp2_keeps_the_table_accuracy_over_its_range():
    for k in range(0, 126 * 64):
        x = -k / 64 - 1 / 3
        x = _value(_bits(x))
        want = 2.0**x
        got = _value(lut_eval.exp2(_bits(x), EXP2))
        assert abs(got - want) <= 2.0**-8 * want, (x, got, want)


def test_a_positive_exp2_input_overflows_by_the_formula():
    assert lut_eval.exp2(_bits(200.0), EXP2) == 0x7F800000


# --- generic ---------------------------------------------------------------


def _identity(range_mode: int, range_exp: int = 3, **out) -> lut_eval.Lut:
    return _load(lut_image(lambda x: x, range_mode, range_exp, OutOfRange(**out)))


V1, V2, V3 = _identity(0), _identity(1), _identity(2)


@pytest.mark.parametrize("lut", [V1, V3], ids=["v1", "v3"])
def test_an_identity_table_interpolates_exactly_on_the_positive_side(lut):
    """Entries k/32 (v1) or k/16 (v3) are exact in 17 bits, so interpolation
    returns x truncated to the 16 fraction bits of t."""
    step = 8 / (256 if lut is V1 else 128)
    for x in (0.0, 0.015625, 0.0201, 1.0, 3.14159, 7.5):
        x = _value(_bits(x))  # an FP32 input
        want = math.floor(x / step * 2**16) / 2**16 * step
        assert _value(lut_eval.generic(_bits(x), lut)) == want, x


def test_v1_last_entry_has_itself_as_neighbour():
    """x in [255/32, 8) reads E[255] and E[255]: 255/32 whatever t."""
    assert lut_eval.generic(_bits(7.99), V1) == _bits(255 / 32)


def test_v2_covers_the_negative_side():
    assert _value(lut_eval.generic(_bits(-1.5), V2)) == -1.5
    assert _value(lut_eval.generic(_bits(0.0), V2)) == 0.0  # +0.0 is in range


def test_v3_negative_side_reads_downward_with_the_lower_neighbour():
    """-0.5 * R/128 = -1/32: i = 127 (f(-0)), neighbour E[126] = f(-1/16), t = 0.5."""
    assert _value(lut_eval.generic(_bits(-1 / 32), V3)) == -1 / 32
    assert _value(lut_eval.generic(_bits(-3.0), V3)) == -3.0
    # Near -R: i = 0, whose neighbour is itself: f(-R + R/128) = -7.9375.
    assert _value(lut_eval.generic(_bits(-7.99), V3)) == -7.9375


def test_minus_zero_is_in_range_for_v1_and_reads_entry_127_for_v3():
    assert lut_eval.generic(0x80000000, V1) == 0x00000000  # E[0] + 0 * d
    assert lut_eval.generic(0x80000000, V3) == 0x80000000  # E[127] = f(-0) = -0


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


def test_the_gelu_table_is_close_to_gelu_in_range_and_its_limits_outside():
    # From 8 - 1/16 up, entry 255 has itself as neighbour: no interpolation.
    for k in range(-999, 992):
        x = k / 125
        want = x * 0.5 * (1 + math.erf(x / math.sqrt(2)))
        got = _value(lut_eval.generic(_bits(x), GELU))
        # 17-bit entries: 2^-9 relative, plus the interpolation error.
        assert abs(got - want) <= 2.0**-8 * abs(want) + 2.0**-10, (x, got, want)
    assert _value(lut_eval.generic(_bits(-8.0), GELU)) == 0.0
    assert _value(lut_eval.generic(_bits(8.0), GELU)) == 8.0
