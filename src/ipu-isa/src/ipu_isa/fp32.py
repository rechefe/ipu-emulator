"""The prototype's FP32 operations, on 32-bit patterns (ADR 0008, N-1).

``ARCH-stage-acc.md``, "Prototype amendment: FP32 arithmetic and the AGG
trees", defines one IEEE 754 binary32 addition, subtraction and
multiplication for MULT, ACC and ``AGG`` (the AaQ LUT evaluator uses only
:func:`scale`): round to nearest even, subnormals kept, and this NaN rule:

======================================  ======================================
Case                                    Result
======================================  ======================================
``a`` is NaN                            ``a`` with its quiet bit (bit 22) set
``a`` is not NaN, ``b`` is NaN          ``b`` with its quiet bit set
``inf + -inf``, ``inf - inf``, ``0*inf``  ``0xFFC00000``
otherwise                               the rounded result (overflow: ±inf)
======================================  ======================================

The functions take and return bit patterns, so a NaN payload survives
whatever the host's float conversions do. The arithmetic itself is a float64
operation of the two exact operands rounded once to float32: for ``+``, ``-``
and ``*`` that equals the binary32 operation (53 >= 2 * 24 + 2).
"""

from __future__ import annotations

import math
import struct
from typing import Final

QUIET_BIT: Final = 1 << 22
SIGN_BIT: Final = 1 << 31
#: The invalid-operation result (x86's default NaN).
DEFAULT_NAN: Final = 0xFFC00000
POSITIVE_INFINITY: Final = 0x7F800000
_EXPONENT_MASK: Final = 0x7F800000
_MANTISSA_MASK: Final = 0x007FFFFF
_WORD: Final = 0xFFFFFFFF


def is_nan(bits: int) -> bool:
    """Whether the pattern *bits* is a NaN."""
    return (bits & _EXPONENT_MASK) == _EXPONENT_MASK and (bits & _MANTISSA_MASK) != 0


def is_inf(bits: int) -> bool:
    """Whether the pattern *bits* is ``+inf`` or ``-inf``."""
    return (bits & ~SIGN_BIT & _WORD) == POSITIVE_INFINITY


def is_finite(bits: int) -> bool:
    """Whether the pattern *bits* is neither an infinity nor a NaN."""
    return (bits & _EXPONENT_MASK) != _EXPONENT_MASK


def to_float(bits: int) -> float:
    """The value of the pattern *bits* (a NaN's payload is not guaranteed)."""
    return float(struct.unpack("<f", struct.pack("<I", bits & _WORD))[0])


def round_to_bits(value: float) -> int:
    """*value* rounded to nearest even FP32, as a pattern; too large is ±inf.

    A NaN *value* gives the default NaN: callers apply the NaN rule first.
    """
    if math.isnan(value):
        return DEFAULT_NAN
    try:
        return int(struct.unpack("<I", struct.pack("<f", value))[0])
    except OverflowError:  # struct refuses a finite value that rounds to inf
        return POSITIVE_INFINITY | (SIGN_BIT if value < 0 else 0)


def _nan_rule(a: int, b: int) -> int | None:
    if is_nan(a):
        return (a | QUIET_BIT) & _WORD
    if is_nan(b):
        return (b | QUIET_BIT) & _WORD
    return None


def _apply(a: int, b: int, exact: float) -> int:
    nan = _nan_rule(a, b)
    if nan is not None:
        return nan
    if math.isnan(exact):
        return DEFAULT_NAN
    return round_to_bits(exact)


def add(a: int, b: int) -> int:
    """``a + b`` (patterns), one binary32 addition with the N-1 NaN rule.

    Args:
        a: The first operand's pattern (its NaN wins).
        b: The second operand's pattern.

    Returns:
        The result's pattern.
    """
    return _apply(a, b, to_float(a) + to_float(b))


def sub(a: int, b: int) -> int:
    """``a - b`` (patterns), as :func:`add`."""
    return _apply(a, b, to_float(a) - to_float(b))


def mul(a: int, b: int) -> int:
    """``a * b`` (patterns), as :func:`add`."""
    return _apply(a, b, to_float(a) * to_float(b))


def scale(bits: int, power: int) -> int:
    """``RNE(y * 2^power)`` to FP32, for the pattern *bits* of ``y``.

    Exact unless the result is subnormal or out of range, where it rounds to
    nearest even, to zero or to infinity. A NaN or infinity is returned as it
    is; a zero keeps its sign.
    """
    if not is_finite(bits):
        return bits & _WORD
    try:
        return round_to_bits(math.ldexp(to_float(bits), power))
    except OverflowError:  # beyond float64 as well
        return POSITIVE_INFINITY | (bits & SIGN_BIT)
