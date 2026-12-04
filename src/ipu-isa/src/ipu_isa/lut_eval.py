"""The AaQ LUT evaluator: a table lookup and range reduction (OQ-38, OQ-47).

``ARCH-stage-aaq-str.md``, "Prototype amendment: the LUT evaluator", defines
how ``reciprocal``, ``rsqrt``, ``exp2`` and ``generic`` read the loaded
256-entry table, as the FPGA prototype's AaQ computes them (rechefe/ipu-fpga
ADR 0004, AaQ MAS section 4). Every function here takes and returns FP32 bit
patterns.

The table is read, not interpolated: an input picks one entry, the entry
nearest it on its side of the table (``RTN(|x| / interval)``, halves up), and
that entry's value is the result. :func:`reciprocal`, :func:`rsqrt` and
:func:`exp2` add the spec's dedicated logic around the read: they reduce the
input to the table's octave and scale the entry by a power of two (an
exponent operation, :func:`ipu_isa.fp32.scale`).

:func:`reciprocal` and :func:`rsqrt` evaluate an input the section 4.3.1
special cases have already handled (the emulator's ``ipu_emu.activations``
applies them): a nonzero finite input for ``reciprocal``, a positive finite
one for ``rsqrt``. :func:`exp2` and :func:`generic` handle every non-NaN
input themselves.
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

_ENTRY_SHIFT: Final = 32 - ENTRY_BITS  # 15
_HALF: Final = ENTRIES // 2  # 128
_SCALE_BIAS: Final = 127
#: A power of two past every FP32 octave: ``exp2(+inf)`` scales entry 0 by it.
_BEYOND: Final = 400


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


def _rtn(u: float) -> int:
    """*u* rounded to the nearest integer, halves up: ``floor(u + 1/2)``.

    Exact here: every *u* is an FP32 value's fraction times a power of two.
    """
    return math.floor(u + 0.5)


def _normalized(bits: int) -> tuple[int, float]:
    """``(e, f)`` with ``|x| = 2^e * (1 + f)``, ``f`` in [0, 1), both exact."""
    mantissa, exponent = math.frexp(abs(fp32.to_float(bits)))
    if mantissa == 0.0:
        raise IsaValueError("the LUT range reduction needs a nonzero input")
    return exponent - 1, 2.0 * mantissa - 1.0


def _scaled(lut: Lut, index: int, power: int, negate: bool = False) -> int:
    """Entry *index* times ``2^power``, its sign flipped if *negate*.

    A NaN entry gives itself, sign and payload unchanged; an infinite or zero
    entry gives the infinity or zero of the result's sign.
    """
    entry = lut.entry(index)
    if fp32.is_nan(entry):
        return entry
    return fp32.scale(entry, power) ^ (fp32.SIGN_BIT if negate else 0)


def reciprocal(x: int, lut: Lut) -> int:
    """``1 / x`` from a ``1 / (1 + k/256)`` table, for a nonzero finite *x*.

    Returns:
        ``sign(x) * scale(E[i], -e)`` with ``i = RTN(256 f)``. An index that
        rounds up to 256 reads entry 0 of the next octave (``e + 1``).
    """
    e, f = _normalized(x)
    index = _rtn(256.0 * f)
    if index == ENTRIES:
        index, e = 0, e + 1
    return _scaled(lut, index, -e, negate=bool(x & fp32.SIGN_BIT))


def rsqrt(x: int, lut: Lut) -> int:
    """``1 / sqrt(x)`` from the two-half ``rsqrt`` table, for a positive finite *x*.

    ``e = 2m + q``: entry ``128*q + RTN(128 f)`` covers ``[1, 2)`` (``q = 0``)
    or ``[2, 4)`` (``q = 1``), and the result is ``scale(E[i], -m)``. Rounding
    up past entry 127 reads entry 128, the next octave's first; past entry 255
    it reads entry 0 with ``m + 1``.
    """
    e, f = _normalized(x)
    m, q = divmod(e, 2)  # floor division, also for a negative e
    index = _HALF * q + _rtn(128.0 * f)
    if index == ENTRIES:
        index, m = 0, m + 1
    return _scaled(lut, index, -m)


def exp2(x: int, lut: Lut) -> int:
    """``2^x`` from a ``2^(k/256)`` table, for a non-NaN *x*.

    ``x = i + h``, ``i = floor(x)``, ``h`` in [0, 1): the result is
    ``scale(E[RTN(256 h)], i)``; an index that rounds up to 256 reads entry 0
    with ``i + 1``. ``-inf`` gives ``+0.0``; ``+inf`` gives entry 0 scaled
    past every octave.
    """
    if fp32.is_inf(x):
        return 0 if x & fp32.SIGN_BIT else _scaled(lut, 0, _BEYOND)
    value = fp32.to_float(x)
    i = math.floor(value)
    index = _rtn(256.0 * (value - i))
    if index == ENTRIES:
        index, i = 0, i + 1
    return _scaled(lut, index, i)


def _out_of_range(x: int, mode: int, constant: int) -> int:
    return x if mode == 0 else constant << _ENTRY_SHIFT


def generic(x: int, lut: Lut) -> int:
    """The loaded function of *x*, by the metadata block (versions 1-3).

    Args:
        x: The input's FP32 pattern.
        lut: The loaded LUT.

    Returns:
        In range, the entry nearest ``|x|`` on *x*'s side; out of range,
        ``x`` or ``decode(pos_c)`` / ``decode(neg_c)`` as ``pos_mode`` /
        ``neg_mode`` choose; a NaN *x* itself.

    Raises:
        IsaValueError: ``range_mode`` 3, which is undefined.
    """
    if fp32.is_nan(x):
        return x
    meta = lut.metadata
    if meta.range_mode == 3:
        raise IsaValueError("LUT range_mode 3 is undefined (OQ-38)")
    span = math.ldexp(1.0, meta.max_exp_num - _SCALE_BIAS)
    value = fp32.to_float(x)
    positive_out, negative_out = _bounds(meta.range_mode, value, span)
    if positive_out:
        return _out_of_range(x, meta.pos_mode, meta.pos_c)
    if negative_out:
        return _out_of_range(x, meta.neg_mode, meta.neg_c)
    return lut.entry(_generic_index(meta.range_mode, x, span))


def _generic_index(range_mode: int, x: int, span: float) -> int:
    """The entry an in-range *x* reads (versions 1-3).

    Versions 1 and 2: ``RTN(|x| * 256 / R)``, at most 255. Version 3:
    ``j = RTN(|x| * 128 / R)``, at most 127, steps from entry 128 up (sign bit
    clear) or from entry 127 down (sign bit set). An index past the last entry
    of its side takes the last entry.
    """
    magnitude = abs(fp32.to_float(x))
    if range_mode != 2:
        return min(_rtn(magnitude * ENTRIES / span), ENTRIES - 1)
    step = min(_rtn(magnitude * _HALF / span), _HALF - 1)
    return _HALF - 1 - step if x & fp32.SIGN_BIT else _HALF + step


def _bounds(range_mode: int, value: float, span: float) -> tuple[bool, bool]:
    """``(out on the positive side, out on the negative side)`` of a non-NaN input."""
    if range_mode == 0:  # 0 <= x < R, -0.0 in range
        return value >= span, value < 0.0
    if range_mode == 1:  # -R < x <= 0, +0.0 in range
        return value > 0.0, value <= -span
    return value >= span, value <= -span  # version 3: -R < x < R
