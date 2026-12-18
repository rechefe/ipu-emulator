"""Differential sweeps of the activations: Python (the reference) against Rust (#344, D11).

An input is an FP32 bit pattern, widened to float64 as the emulator loads an
R_ACC lane (``load_acc(...).tolist()``). Each function runs on both sides and
the results are compared as float64 bit patterns, together with whether the
call raised and which exception: no tolerance, so a NaN payload or the sign of
a zero counts.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ipu_emu.activations import ActivationParams, apply_aaq_activation, apply_activation
from ipu_emu.errors import EmulatorError
from ipu_emu.rust_model import (
    _STATUS_EMULATOR_ERROR,
    _STATUS_OK,
    _STATUS_OVERFLOW,
    _native_aaq_activation,
    _native_activation,
)
from ipu_isa.activations import (
    AAQ_ACTIVATION_FN_NAMES,
    AAQ_GENERIC,
    ACTIVATION_FN_NAMES,
)

Bits = npt.NDArray[np.uint32]
Native = Callable[[npt.NDArray[np.float64]], tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]]


@dataclass(frozen=True)
class Function:
    """One activation, as both sides compute it."""

    name: str
    python: Callable[[float], float]
    native: Native

    def __str__(self) -> str:
        return self.name


def exact_functions(params: ActivationParams | None = None) -> list[Function]:
    """``ACTIVATE.EXACT``'s fifteen functions (``apply_activation``), with ``params``
    passed as the emulator passes the state's."""
    p = ActivationParams() if params is None else params
    return [
        Function(
            f"exact.{name}",
            functools.partial(
                apply_activation,
                fn_id,
                elu_alpha=p.elu_alpha,
                window_a=p.window_a,
                window_b=p.window_b,
            ),
            functools.partial(_native_activation, fn_id, params=p),
        )
        for fn_id, name in enumerate(ACTIVATION_FN_NAMES)
    ]


def aaq_functions() -> list[Function]:
    """``ACTIVATE.QUANTIZE``'s functions (``apply_aaq_activation``) but
    ``generic``, which runs a Python function the test declares."""
    return [
        Function(
            f"aaq.{name}",
            functools.partial(apply_aaq_activation, fn_id),
            functools.partial(_native_aaq_activation, fn_id),
        )
        for fn_id, name in enumerate(AAQ_ACTIVATION_FN_NAMES)
        if fn_id != AAQ_GENERIC
    ]


def all_functions() -> list[Function]:
    """Every activation with a Rust port."""
    return exact_functions() + aaq_functions()


def _f32(value: float) -> int:
    return int(np.array([value], dtype=np.float32).view(np.uint32)[0])


#: The inputs where a function changes branch or a libm function its regime,
#: as FP32 values; :func:`edge_bits` adds their neighbours.
_THRESHOLDS = (
    0.0,
    0.1,  # window's default b
    1.0,
    6.0,  # relu6
    20.0,  # softplus
    -20.0,
    0.5,
    -0.5,
    2.0**-126,  # the smallest normal: AaQ's subnormal special case
    2.0**-127,
    709.782712893384 / math.log(2.0),  # exp2's overflow, about 1024
    -1022.0,  # 2 ** x turns subnormal
    -1074.0,  # ... and underflows
    -1075.0,
    -745.1332191019411,  # exp underflows to 0
    709.782712893384,  # exp overflows
    0.6931471805599453,
    19.0615,  # tanh saturates in double near 19.06
    -19.0615,
    5.9,  # erf saturates near 5.9
    -5.9,
    27.0,
    -27.0,
    1e-8,
    3.4028234663852886e38,
)

_NAN_PATTERNS = (
    0x7FC00000,  # the default quiet NaN
    0xFFC00000,  # its negative
    0x7F800001,  # the smallest signalling NaN payload
    0xFF800001,
    0x7FBFFFFF,  # the largest signalling payload
    0x7FFFFFFF,  # the largest quiet payload
    0xFFFFFFFF,
    0x7FC00001,
    0x7FD55555,
    0xFFAAAAAA,
)


def edge_bits(neighbours: int = 64) -> Bits:
    """Special FP32 inputs: zeros, subnormal and normal limits, infinities, NaN
    payloads (quiet and signalling, both signs), and each threshold of
    ``_THRESHOLDS`` with ``neighbours`` FP32 values on each side, both signs."""
    specials = [
        0x00000000,
        0x00000001,
        0x007FFFFF,
        0x00800000,
        0x3F800000,
        0x7F7FFFFF,
        0x7F800000,
        *_NAN_PATTERNS,
    ]
    out: set[int] = set()
    for bits in specials:
        out.add(bits)
        out.add(bits ^ 0x80000000)
    for threshold in _THRESHOLDS:
        centre = _f32(abs(threshold))
        for delta in range(-neighbours, neighbours + 1):
            bits = centre + delta
            if 0 <= bits <= 0x7F800000:
                out.add(bits)
                out.add(bits | 0x80000000)
    return np.array(sorted(out), dtype=np.uint32)


def grid_bits(low: int) -> Bits:
    """The 65,536 FP32 patterns ``(high << 16) | low``: every sign, exponent and
    top seven mantissa bits, with the bottom sixteen fixed to ``low``."""
    return (np.arange(1 << 16, dtype=np.uint32) << np.uint32(16)) | np.uint32(low)


def random_bits(count: int, seed: int) -> Bits:
    """``count`` uniformly random FP32 patterns (every exponent equally likely)."""
    return np.random.default_rng(seed).integers(0, 1 << 32, count, dtype=np.uint32)


def widen(bits: Bits) -> npt.NDArray[np.float64]:
    """FP32 patterns as the emulator loads lanes: numpy's float64 widening."""
    with np.errstate(all="ignore"):
        return bits.view(np.float32).astype(np.float64)


def _python_batch(
    fn: Callable[[float], float], xs: list[float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    status = np.zeros(len(xs), dtype=np.uint8)
    try:
        values = list(map(fn, xs))
    except (OverflowError, EmulatorError):
        values = []
        for i, x in enumerate(xs):
            try:
                values.append(fn(x))
            except OverflowError:
                values.append(0.0)
                status[i] = _STATUS_OVERFLOW
            except EmulatorError:
                values.append(0.0)
                status[i] = _STATUS_EMULATOR_ERROR
    return np.array(values, dtype=np.float64), status


@dataclass
class Mismatch:
    """One input on which the two sides differ."""

    function: str
    x_bits: int
    python: str
    rust: str

    def __str__(self) -> str:
        return f"{self.function}(0x{self.x_bits:016x}): python {self.python}, rust {self.rust}"


def _describe(value: np.float64, status: int) -> str:
    if status == _STATUS_OVERFLOW:
        return "OverflowError"
    if status == _STATUS_EMULATOR_ERROR:
        return "EmulatorError"
    return f"0x{int(np.array([value]).view(np.uint64)[0]):016x} ({float(value)!r})"


def compare(
    function: Function, xs: npt.NDArray[np.float64], chunk: int = 1 << 16
) -> tuple[int, list[Mismatch]]:
    """Run ``function`` on both sides over ``xs``.

    Returns:
        The number of inputs compared and the first mismatches (at most 20).
    """
    mismatches: list[Mismatch] = []
    for start in range(0, len(xs), chunk):
        part = xs[start : start + chunk]
        want, want_status = _python_batch(function.python, part.tolist())
        got, got_status = function.native(part)
        ok = want_status == _STATUS_OK
        same = (want_status == got_status) & (~ok | (want.view(np.uint64) == got.view(np.uint64)))
        for i in np.flatnonzero(~same)[: 20 - len(mismatches)]:
            mismatches.append(
                Mismatch(
                    function.name,
                    int(part[i : i + 1].view(np.uint64)[0]),
                    _describe(want[i], int(want_status[i])),
                    _describe(got[i], int(got_status[i])),
                )
            )
    return len(xs), mismatches


def compare_all(functions: Iterable[Function], xs: npt.NDArray[np.float64]) -> list[Mismatch]:
    """:func:`compare` of every function; every mismatch found."""
    found: list[Mismatch] = []
    for function in functions:
        found.extend(compare(function, xs)[1])
    return found
