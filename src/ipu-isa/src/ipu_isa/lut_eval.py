"""The AaQ LUT evaluator: interpolation and range reduction (ADR 0008, OQ-38, OQ-47).

``ARCH-stage-aaq-str.md``, "Prototype amendment: the LUT evaluator", defines
how ``reciprocal``, ``rsqrt``, ``exp2`` and ``generic`` read the loaded
256-entry table. Every function here takes and returns FP32 bit patterns and
computes with the FP32 operations of :mod:`ipu_isa.fp32`.

:func:`reciprocal`, :func:`rsqrt` and :func:`exp2` evaluate the table for an
input the section 4.3.1 special cases have already handled (the emulator's
``ipu_emu.activations`` applies them): a nonzero finite input for
``reciprocal``, a positive finite one for ``rsqrt``, a finite one at or below
zero for ``exp2``. :func:`generic` handles every input itself.

The shared step: a function picks an entry ``i`` and a fraction
``t = t16 / 2^16`` (``t16`` truncated), and :func:`interpolate` returns
``add(E[i], mul(t, sub(right, E[i])))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from ipu_isa import fp32
from ipu_isa.errors import IsaValueError
from ipu_isa.lut import (
    ENTRIES,
    ENTRY_BITS,
    TABLE_BITS,
    LutMetadata,
    decode_metadata,
    table_entries,
)

#: The right neighbour of entry 255 in the fixed-range tables: 0.5.
FIXED_LAST_NEIGHBOUR: Final = 0x3F000000
_FRACTION_BITS: Final = 16
_ENTRY_SHIFT: Final = 32 - ENTRY_BITS  # 15
_HALF: Final = ENTRIES // 2  # 128
_SCALE_BIAS: Final = 127


@dataclass(frozen=True)
class Lut:
    """A loaded LUT: the 256 entry codes and the decoded metadata block."""

    entries: tuple[int, ...]
    metadata: LutMetadata

    @classmethod
    def from_image(cls, image: int) -> Lut:
        """The LUT whose register image is *image*: table bits, then metadata.

        Args:
            image: Table bits ``[4351:0]``, the 46-bit metadata block above them.

        Returns:
            The decoded LUT.
        """
        table = image & ((1 << TABLE_BITS) - 1)
        return cls(tuple(table_entries(table)), decode_metadata(image >> TABLE_BITS))

    def entry(self, index: int) -> int:
        """Entry *index* decoded to its FP32 pattern ``{entry, 15'b0}``."""
        return self.entries[index] << _ENTRY_SHIFT


def interpolate(lut: Lut, index: int, t16: int, right: int) -> int:
    """``E[index] + t * (right - E[index])`` in three FP32 operations.

    Args:
        lut: The loaded LUT.
        index: The entry, 0-255.
        t16: The fraction ``t = t16 / 2^16``, 0 to ``2^16 - 1``.
        right: The right neighbour's FP32 pattern.

    Returns:
        The interpolated FP32 pattern.
    """
    left = lut.entry(index)
    t = fp32.round_to_bits(t16 / (1 << _FRACTION_BITS))  # exact: 16 bits
    return fp32.add(left, fp32.mul(t, fp32.sub(right, left)))


def _split(u: float) -> tuple[int, int]:
    """``(floor(u), floor(frac(u) * 2^16))`` of an exact non-negative *u*."""
    whole = math.floor(u)
    return whole, math.floor((u - whole) * (1 << _FRACTION_BITS))


def _normalized(bits: int) -> tuple[int, float]:
    """``(e, f)`` with ``|x| = 2^e * (1 + f)``, ``f`` in [0, 1), both exact."""
    mantissa, exponent = math.frexp(abs(fp32.to_float(bits)))
    if mantissa == 0.0:
        raise IsaValueError("the LUT range reduction needs a nonzero input")
    return exponent - 1, 2.0 * mantissa - 1.0


def _fixed(lut: Lut, u: float, offset: int = 0) -> int:
    index, t16 = _split(u)
    index += offset
    right = FIXED_LAST_NEIGHBOUR if index == ENTRIES - 1 else lut.entry(index + 1)
    return interpolate(lut, index, t16, right)


def reciprocal(x: int, lut: Lut) -> int:
    """``1 / x`` from a ``1 / (1 + k/256)`` table, for a nonzero finite *x*.

    Returns:
        ``sign(x) * scale(y, -e)``: the scaled result with *x*'s sign bit
        added (flipped, should the table hold a negative value).
    """
    e, f = _normalized(x)
    y = fp32.scale(_fixed(lut, 256.0 * f), -e)
    return y ^ (x & fp32.SIGN_BIT)


def rsqrt(x: int, lut: Lut) -> int:
    """``1 / sqrt(x)`` from the two-half ``rsqrt`` table, for a positive finite *x*.

    ``e = 2m + q``: entry ``128*q + floor(128 f)`` covers ``[1, 2)`` (``q = 0``)
    or ``[2, 4)`` (``q = 1``), and the result is ``scale(y, -m)``.
    """
    e, f = _normalized(x)
    m, q = divmod(e, 2)  # floor division, also for a negative e
    return fp32.scale(_fixed(lut, 128.0 * f, _HALF * q), -m)


def exp2(x: int, lut: Lut) -> int:
    """``2^x`` from a ``2^(-k/256)`` table, for a finite *x* (a positive *x*
    overflows to ``+inf``, the formula's value: the emulator refuses it).

    ``a = -x``, ``m = floor(a)``, ``h = a - m``: ``2^x = 2^-m * 2^-h``.
    """
    a = -fp32.to_float(x)
    m = math.floor(a)
    return fp32.scale(_fixed(lut, 256.0 * (a - m)), -m)


def _out_of_range(x: int, mode: int, constant: int) -> int:
    return x if mode == 0 else constant << _ENTRY_SHIFT


def generic(x: int, lut: Lut) -> int:
    """The loaded function of *x*, by the metadata block (versions 1-3).

    Args:
        x: The input's FP32 pattern.
        lut: The loaded LUT.

    Returns:
        The interpolated value in range; out of range, ``x`` or ``decode(pos_c)``
        / ``decode(neg_c)`` as ``pos_mode`` / ``neg_mode`` choose; a NaN *x*
        quiet.

    Raises:
        IsaValueError: ``range_mode`` 3, which is undefined.
    """
    if fp32.is_nan(x):
        return x | fp32.QUIET_BIT
    meta = lut.metadata
    if meta.range_mode == 3:
        raise IsaValueError("LUT range_mode 3 is undefined (OQ-38)")
    span = math.ldexp(1.0, meta.max_exp_num - _SCALE_BIAS)
    value = fp32.to_float(x)
    negative = bool(x & fp32.SIGN_BIT)
    positive_out, negative_out = _bounds(meta.range_mode, value, span)
    if positive_out:
        return _out_of_range(x, meta.pos_mode, meta.pos_c)
    if negative_out:
        return _out_of_range(x, meta.neg_mode, meta.neg_c)
    if meta.range_mode == 2:
        return _version3(lut, abs(value) * _HALF / span, negative)
    index, t16 = _split(abs(value) * ENTRIES / span)
    right = lut.entry(min(index + 1, ENTRIES - 1))
    return interpolate(lut, index, t16, right)


def _bounds(range_mode: int, value: float, span: float) -> tuple[bool, bool]:
    """``(out on the positive side, out on the negative side)`` of a non-NaN input."""
    if range_mode == 0:  # 0 <= x < R, -0.0 in range
        return value >= span, value < 0.0
    if range_mode == 1:  # -R < x <= 0, +0.0 in range
        return value > 0.0, value <= -span
    return value >= span, value <= -span  # version 3: -R < x < R


def _version3(lut: Lut, u: float, negative: bool) -> int:
    """Version 3 in range: sign bit clear from entry 128 up, set from 127 down."""
    step, t16 = _split(u)
    if negative:
        index = _HALF - 1 - step
        right = lut.entry(max(index - 1, 0))
    else:
        index = _HALF + step
        right = lut.entry(min(index + 1, ENTRIES - 1))
    return interpolate(lut, index, t16, right)
