"""Element-wise activation math the emulator applies in the AaQ stages (ADR 0007).

Two sets of functions:

* :func:`apply_aaq_activation` -- ``ACTIVATE.QUANTIZE``'s seven functions in
  the ``ARCH-stage-aaq-str.md`` encoding (``AaqActivationFn``), with the
  architecture's special cases (§4.3.1). ``reciprocal``, ``rsqrt``, ``exp2``
  and ``generic`` are evaluated from the loaded LUT by ``ipu_isa.lut_eval``
  (ADR 0008; the AaQ amendment, "the LUT evaluator").
* :func:`apply_activation` -- the emulator-only ``ACTIVATE.EXACT``'s
  thirteen functions (``ActivationFn``). α for ``elu`` defaults to
  ``DEFAULT_ELU_ALPHA`` below, and the ``window`` bounds ``[a, b)`` default to
  ``DEFAULT_WINDOW_A`` / ``DEFAULT_WINDOW_B``; override per run with an
  :class:`ActivationParams` given to the :class:`ipu_emu.ipu_state.IpuState`
  constructor, or with :meth:`IpuState.set_activation_alphas` (not CR-visible).

See ``docs/content/reference/isa/activate-quantize.md`` for calibration and
pipeline notes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ipu_emu.errors import EmulatorError
from ipu_isa import fp32, lut_eval
from ipu_isa.activations import (
    AAQ_EXP2,
    AAQ_GENERIC,
    AAQ_IDENTITY,
    AAQ_RECIPROCAL,
    AAQ_RELU,
    AAQ_RELU6,
    AAQ_RSQRT,
    ACTIVATION_COUNT,
    ACTIVATION_ELU,
    ACTIVATION_EXP2,
    ACTIVATION_GELU,
    ACTIVATION_IDENTITY,
    ACTIVATION_RECIPROCAL,
    ACTIVATION_RELU,
    ACTIVATION_RELU6,
    ACTIVATION_RSQRT,
    ACTIVATION_SIGMOID,
    ACTIVATION_SILU,
    ACTIVATION_SOFTPLUS,
    ACTIVATION_TANH,
    ACTIVATION_WINDOW,
)
from ipu_isa.errors import IsaValueError

# Default α value — virtual configuration outside the ISA (issue #77).
# Mutable so tests can monkeypatch; ``IpuState`` normally snapshots this at init.
DEFAULT_ELU_ALPHA: float = 1.0

# Default window bounds [a, b) for ``window`` — virtual configuration outside the
# ISA, same mechanism as α. Provisional values pending calibration.
DEFAULT_WINDOW_A: float = 0.0
DEFAULT_WINDOW_B: float = 0.1


def _default_elu_alpha() -> float:
    # Read when a value is built, so a monkeypatched default applies.
    return float(DEFAULT_ELU_ALPHA)


def _default_window_a() -> float:
    return float(DEFAULT_WINDOW_A)


def _default_window_b() -> float:
    return float(DEFAULT_WINDOW_B)


@dataclass(frozen=True, slots=True)
class ActivationParams:
    """The activation parameters ``ACTIVATE`` reads (emulator-only; not CR).

    An omitted field takes the module default at the time the value is built.

    Attributes:
        elu_alpha: α of ``elu``.
        window_a: Lower bound (inclusive) of ``window``.
        window_b: Upper bound (exclusive) of ``window``.
    """

    elu_alpha: float = field(default_factory=_default_elu_alpha)
    window_a: float = field(default_factory=_default_window_a)
    window_b: float = field(default_factory=_default_window_b)

    def __post_init__(self) -> None:
        for name in ("elu_alpha", "window_a", "window_b"):
            object.__setattr__(self, name, float(getattr(self, name)))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _softplus(x: float) -> float:
    # log(1+exp(x)); stable for large |x|
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def apply_activation(
    fn_id: int,
    x: float,
    *,
    elu_alpha: float | None = None,
    window_a: float | None = None,
    window_b: float | None = None,
) -> float:
    """Apply activation ``fn_id`` (0–12) to scalar ``x``. Unknown ids → identity.

    If ``elu_alpha`` / ``window_a`` / ``window_b`` are omitted, the values come
    from the module ``DEFAULT_ELU_ALPHA`` / ``DEFAULT_WINDOW_A`` /
    ``DEFAULT_WINDOW_B`` constants (snapshotted onto
    :class:`ipu_emu.ipu_state.IpuState` at construction for ``ACTIVATE``).
    Passing explicit values overrides those defaults for this call.
    """
    k = int(fn_id) & 0xFFFFFFFF
    if k >= ACTIVATION_COUNT:
        return x

    ea = _default_elu_alpha() if elu_alpha is None else float(elu_alpha)
    wa = DEFAULT_WINDOW_A if window_a is None else float(window_a)
    wb = DEFAULT_WINDOW_B if window_b is None else float(window_b)

    if k == ACTIVATION_IDENTITY:
        return x
    if k == ACTIVATION_RELU:
        return x if x > 0.0 else 0.0
    if k == ACTIVATION_RELU6:
        return min(max(x, 0.0), 6.0)
    if k == ACTIVATION_SIGMOID:
        return _sigmoid(x)
    if k == ACTIVATION_TANH:
        return math.tanh(x)
    if k == ACTIVATION_GELU:
        return x * _norm_cdf(x)
    if k == ACTIVATION_SOFTPLUS:
        return _softplus(x)
    if k == ACTIVATION_ELU:
        return x if x >= 0.0 else ea * (math.exp(x) - 1.0)
    if k == ACTIVATION_EXP2:
        return math.exp(x * math.log(2.0))
    if k == ACTIVATION_RECIPROCAL:
        return 1.0 / x if x != 0.0 else 0.0
    if k == ACTIVATION_RSQRT:
        return 1.0 / math.sqrt(x) if x > 0.0 else 0.0
    if k == ACTIVATION_SILU:
        return x * _sigmoid(x)
    if k == ACTIVATION_WINDOW:
        # Rectangular window: 1 inside the half-open range [a, b), 0 elsewhere.
        return 1.0 if wa <= x < wb else 0.0
    return x


#: The ARCH special-case epsilon of ``reciprocal`` and ``rsqrt`` (§4.3.1).
AAQ_EPSILON = 2.0**-127
#: Below this magnitude an FP32 value is subnormal (or zero).
_SMALLEST_NORMAL = 2.0**-126
#: ``rsqrt`` of a negative input (§4.3.1).
_RSQRT_NAN = 0x7FC00000


def _is_subnormal(x: float) -> bool:
    return abs(x) < _SMALLEST_NORMAL


def _bits(x: float) -> int:
    return fp32.round_to_bits(x)  # exact: x is an FP32 value


def _plus_epsilon(x: float) -> int:
    """§4.3.1: a zero or subnormal input becomes ``x ± 2^-127`` (by its sign), exactly."""
    if not _is_subnormal(x):
        return _bits(x)
    return _bits(x - AAQ_EPSILON if math.copysign(1.0, x) < 0 else x + AAQ_EPSILON)


def _reciprocal(x: float, lut: lut_eval.Lut) -> float:
    if math.isinf(x):
        return 0.0
    return fp32.to_float(lut_eval.reciprocal(_plus_epsilon(x), lut))


def _rsqrt(x: float, lut: lut_eval.Lut) -> float:
    if math.isinf(x) and x > 0:
        return 0.0
    if x < 0:
        return fp32.to_float(_RSQRT_NAN)  # quantizing it raises: NX8 has no NaN (ADR 0007)
    return fp32.to_float(lut_eval.rsqrt(_plus_epsilon(x), lut))


def _exp2(x: float, lut: lut_eval.Lut) -> float:
    if x > 0:
        raise EmulatorError(f"exp2 of a positive input ({x!r}) is not supported (ARCH §4.3.1)")
    if math.isinf(x):
        return 0.0
    return fp32.to_float(lut_eval.exp2(_bits(x), lut))


def _generic(x: float, lut: lut_eval.Lut) -> float:
    try:
        return fp32.to_float(lut_eval.generic(_bits(x), lut))
    except IsaValueError as error:
        raise EmulatorError(f"ACTIVATE.QUANTIZE generic: {error}") from None


#: The functions evaluated from the LUT.
_LUT_FUNCTIONS = {
    AAQ_RECIPROCAL: _reciprocal,
    AAQ_RSQRT: _rsqrt,
    AAQ_EXP2: _exp2,
    AAQ_GENERIC: _generic,
}


def reads_lut(fn_id: int) -> bool:
    """Whether ``ACTIVATE.QUANTIZE``'s activation *fn_id* is evaluated from the LUT."""
    return fn_id in _LUT_FUNCTIONS


def apply_aaq_activation(fn_id: int, x: float, lut: lut_eval.Lut | None = None) -> float:
    """``ACTIVATE.QUANTIZE``'s activation ``fn_id`` (``AaqActivationFn``) of *x*.

    ``identity``, ``relu`` and ``relu6`` are exact. ``reciprocal``, ``rsqrt``,
    ``exp2`` and ``generic`` are evaluated from *lut* (``ipu_isa.lut_eval``)
    after the ``ARCH-stage-aaq-str.md`` §4.3.1 special cases: ``reciprocal``
    and ``rsqrt`` of a subnormal (or zero) input evaluate ``x ± 2^-127`` by the
    input's sign; of ``+inf`` they are 0 (``reciprocal`` of ``-inf`` too);
    ``rsqrt`` of a negative input is NaN; ``exp2(-inf)`` is 0. A NaN input
    stays NaN (quantizing it raises).

    Args:
        fn_id: The activation's encoding, 0-6.
        x: An FP32 value.
        lut: The loaded LUT; needed only by the LUT functions (:func:`reads_lut`).

    Returns:
        The activated value, an FP32 value.

    Raises:
        EmulatorError: ``exp2`` of a positive input; ``generic`` with
            ``range_mode`` 3; a LUT function with no *lut*; an encoding with no
            function (7).
    """
    if math.isnan(x):
        return x
    if fn_id == AAQ_IDENTITY:
        return x
    if fn_id == AAQ_RELU:
        return x if x > 0.0 else 0.0
    if fn_id == AAQ_RELU6:
        return min(max(x, 0.0), 6.0)
    evaluate = _LUT_FUNCTIONS.get(fn_id)
    if evaluate is None:
        raise EmulatorError(f"ACTIVATE.QUANTIZE activation_fn {fn_id} names no function")
    if lut is None:
        raise EmulatorError(f"ACTIVATE.QUANTIZE activation_fn {fn_id} reads the LUT; none given")
    return evaluate(x, lut)
