"""NX8 inputs for the Rust-vs-Python differential tests (#344): every format,
and rows that reach every branch and rounding boundary of ``ipu_isa.nx8``."""

from __future__ import annotations

import struct
from collections.abc import Iterator

import numpy as np

from ipu_isa.nx8 import ROW_ELEMENTS, Nx8Format


def all_formats() -> list[Nx8Format]:
    """Every valid NX8 format: each static (sign, fe, width), and the dynamic one."""
    formats = [
        Nx8Format(sign=sign, exp_format=fe, num_bits=bits)
        for sign in (0, 1)
        for bits in range(1, 9)
        for fe in range(1, 8)
        if fe + sign <= bits
    ]
    return [*formats, Nx8Format(sign=1, exp_format=0, num_bits=8, dynamic=True)]


def _f32(sign: int, exp: int, mantissa: int) -> float:
    bits = (sign << 31) | (exp << 23) | mantissa
    return struct.unpack("<f", struct.pack("<I", bits))[0]


#: Tails below a bit position: exactly half, just below and above it, all
#: ones (a round that carries out) and zero.
def _tails(position: int) -> list[int]:
    if position == 0:
        return [0]
    half = 1 << (position - 1)
    full = (1 << position) - 1
    return sorted({0, half, half - 1, min(half + 1, full), full})


def rounding_rows(rng: np.random.Generator) -> Iterator[list[float]]:
    """Rows of a scale anchor and elements whose mantissa tails sit on a
    rounding boundary below every bit position, at distances 0 to 12 below the
    scale (the direct and clamp branches of every width)."""
    for scale in (1, 127, 200, 254):
        row: list[float] = [_f32(0, scale, 0)]
        for distance in range(13):
            exp = scale - distance
            if exp < 0:
                continue
            for position in range(24):
                for tail in _tails(position):
                    top = int(rng.integers(0, 1 << 23)) >> position << position
                    mantissa = (top | tail) & 0x7FFFFF
                    row.append(_f32(int(rng.integers(0, 2)), exp, mantissa))
                    if len(row) == ROW_ELEMENTS:
                        yield row
                        row = [_f32(0, scale, 0)]
        if len(row) > 1:
            yield row


def special_rows() -> list[list[float]]:
    """Rows of zeros, subnormals, infinities, FP32 limits and doubles beyond FP32."""
    inf = float("inf")
    big = 3.4028234663852886e38
    tiny = 1.401298464324817e-45
    return [
        [0.0] * ROW_ELEMENTS,
        [-0.0, 0.0, tiny, -tiny, 1.1754942106924411e-38, -1e-40],
        [inf, -inf, 1.0, -1.0],
        [inf, -inf],
        [big, -big, 1.0, 0.5, 2.0**-149],
        [1e39, -1e39, 3.4028235677973366e38, 3.40282357e38, -1.0],  # beyond FP32: infinities
        [1.0000000596046448, 1.0000001788139343, 0.99999997, 2.0**-130],  # not FP32: rounded
        [],
        [1.0],
        [-1.0] * ROW_ELEMENTS,
        [2.0**e for e in range(-149, 128, 3)][:ROW_ELEMENTS],
        [-(2.0**e) for e in range(127, -150, -3)][:ROW_ELEMENTS],
    ]


def random_rows(rng: np.random.Generator, count: int) -> Iterator[list[float]]:
    """``count`` rows of FP32 values: random lengths, exponents spread over
    narrow or wide ranges around a random centre, random signs."""
    for _ in range(count):
        length = int(rng.choice([ROW_ELEMENTS, int(rng.integers(1, ROW_ELEMENTS + 1))]))
        centre = int(rng.integers(1, 255))
        spread = int(rng.choice([0, 1, 2, 4, 8, 16, 64, 255]))
        exps = np.clip(centre - rng.integers(0, spread + 1, length), 0, 254)
        mantissas = rng.integers(0, 1 << 23, length)
        signs = rng.integers(0, 2, length)
        yield [_f32(int(s), int(e), int(m)) for s, e, m in zip(signs, exps, mantissas, strict=True)]


def random_active(rng: np.random.Generator, length: int) -> list[bool] | None:
    """``None`` (every element active) half the time, else a random mask."""
    if rng.integers(0, 2):
        return None
    return [bool(b) for b in rng.integers(0, 2, length)]
