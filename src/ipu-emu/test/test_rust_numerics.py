"""The Rust port's numerics against the Python emulator's, bit for bit (#344, D11).

The Python functions are the reference: ``ipu_emu.activations``,
``ipu_emu.numerics`` and ``ipu_isa.nx8``. Each test runs the same inputs
through both and compares bit patterns (and which exception was raised), with
no tolerance. The activations are swept over FP32 inputs (a sample here; the
heavy tier's ``test_rust_numerics_sweep`` sweeps more), NX8 decoding over every
format, code and metadata word, NX8 encoding over every format with rows that
reach every branch and rounding boundary.
"""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from numerics_sweep import (
    aaq_functions,
    all_functions,
    compare,
    edge_bits,
    exact_functions,
    grid_bits,
    random_bits,
    widen,
)
from nx8_rows import all_formats, random_active, random_rows, rounding_rows, special_rows

from ipu_emu.activations import AaqOptions, ActivationParams, apply_aaq_activation
from ipu_emu.errors import EmulatorError
from ipu_emu.numerics import codec_for, nx8_table
from ipu_emu.rust_model import (
    _STATUS_OK,
    _STATUS_OVERFLOW,
    _extension,
    _native_aaq_error,
    _native_lanes,
    _native_narrow,
    _native_nx8_decode,
    _native_nx8_dynamic_scores,
    _native_nx8_encode_row,
    _native_nx8_table,
    _native_pack_f32,
    _native_widen,
)
from ipu_isa.activations import AAQ_EXP2, AAQ_GENERIC
from ipu_isa.errors import IsaValueError
from ipu_isa.formats import ElementFormat
from ipu_isa.nx8 import decode_element, dynamic_scores, encode_row, metadata_word

SEED = 344


def _sample_bits() -> np.ndarray:
    """About 200,000 FP32 inputs: the edges, two full grids of sign, exponent
    and top mantissa bits, and 2^16 random patterns."""
    parts = [edge_bits(), grid_bits(0x0000), grid_bits(0xFFFF), random_bits(1 << 16, SEED)]
    return np.unique(np.concatenate(parts))


_SAMPLE = widen(_sample_bits())


@pytest.mark.parametrize("function", all_functions(), ids=str)
def test_activation_matches_python_on_the_sample(function):
    count, mismatches = compare(function, _SAMPLE)
    assert count > 190_000
    assert not mismatches, "\n".join(map(str, mismatches))


@pytest.mark.parametrize(
    "params",
    [
        ActivationParams(elu_alpha=0.5, window_a=-1.0, window_b=1.0),
        ActivationParams(elu_alpha=-2.0, window_a=0.1, window_b=0.1),
        ActivationParams(elu_alpha=1e30, window_a=-math.inf, window_b=math.inf),
        ActivationParams(elu_alpha=math.inf, window_a=6.0, window_b=-6.0),
        ActivationParams(elu_alpha=0.0, window_a=-0.0, window_b=0.0),
    ],
    ids=repr,
)
def test_parameterised_activations_match_python(params):
    by_name = {f.name: f for f in exact_functions(params)}
    xs = widen(np.unique(np.concatenate([edge_bits(), random_bits(1 << 14, SEED + 1)])))
    for name in ("exact.elu", "exact.window"):
        _, mismatches = compare(by_name[name], xs)
        assert not mismatches, "\n".join(map(str, mismatches))


def _python_error(fn_id: int, x: float) -> str | None:
    try:
        apply_aaq_activation(fn_id, x, AaqOptions())
    except EmulatorError as error:
        return str(error)
    return None


def test_aaq_errors_have_python_messages():
    xs = widen(np.concatenate([edge_bits(4), random_bits(4096, SEED + 2)])).tolist()
    xs += [1e16, 1.5e16, 1e15, 1e-5, 1e-4, 123456.789, 5e-324]
    for x in xs:
        assert _native_aaq_error(AAQ_EXP2, x) == _python_error(AAQ_EXP2, x), (
            _native_aaq_error(AAQ_EXP2, x),
            _python_error(AAQ_EXP2, x),
        )
    for fn_id in (AAQ_GENERIC, 7, 8, 1 << 31):
        assert _native_aaq_error(fn_id, 1.0) == _python_error(fn_id, 1.0)


def test_every_aaq_function_but_generic_is_swept():
    # generic runs a Python function a test declares: the Rust port calls it back.
    assert {f.name for f in aaq_functions()} == {
        "aaq.identity",
        "aaq.relu",
        "aaq.relu6",
        "aaq.reciprocal",
        "aaq.rsqrt",
        "aaq.exp2",
    }


# ---------------------------------------------------------------------------
# FP32 lanes: widening, the stores' rounding, first-NaN-wins
# ---------------------------------------------------------------------------


def test_widening_matches_numpy():
    bits = _sample_bits()
    got = _native_widen(bits)
    assert np.array_equal(got.view(np.uint64), widen(bits).view(np.uint64))


def _f64_edges() -> np.ndarray:
    """Doubles on and next to every FP32 rounding boundary: an FP32 value plus
    half its ulp (a tie), one double ulp either side of it, the overflow
    boundary, the subnormal range, and NaN payloads FP32 keeps or drops."""
    f32 = np.unique(np.concatenate([edge_bits(2), random_bits(1 << 12, SEED + 3)]))
    finite = widen(f32[np.isfinite(f32.view(np.float32))])
    with np.errstate(all="ignore"):
        up = widen(f32[np.isfinite(f32.view(np.float32))] + np.uint32(1))
    half = finite + (up - finite) / 2
    halves = half[np.isfinite(half)]
    near = np.concatenate([np.nextafter(halves, np.inf), np.nextafter(halves, -np.inf)])
    nans = np.array(
        [
            0x7FF8000000000000,
            0xFFF8000000000001,
            0x7FF0000000000001,
            0x7FFFFFFFE0000000,
            0x7FF00000_1FFFFFFF,
            0xFFF4000000000000,
        ],
        dtype=np.uint64,
    ).view(np.float64)
    limits = np.array(
        [
            3.4028235677973366e38,
            3.4028235677973362e38,
            1e300,
            -1e300,
            2.0**-150,
            2.0**-151,
            3 * 2.0**-151,
            5e-324,
            math.inf,
            -math.inf,
        ]
    )
    return np.concatenate([finite, halves, near, nans, limits, -limits])


def _f64_random(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 1 << 64, count, dtype=np.uint64).view(np.float64)


def test_narrowing_matches_numpy():
    xs = np.concatenate([_f64_edges(), _f64_random(1 << 18, SEED + 4)])
    with np.errstate(all="ignore"):
        want = xs.astype(np.float32).view(np.uint32)
    assert np.array_equal(_native_narrow(xs), want)


def test_packing_matches_struct():
    xs = np.concatenate([_f64_edges(), _f64_random(1 << 16, SEED + 5)])
    bits, status = _native_pack_f32(xs)
    for x, got, code in zip(xs.tolist(), bits.tolist(), status.tolist(), strict=True):
        try:
            want = struct.unpack("<I", struct.pack("<f", x))[0]
        except OverflowError:
            assert code == _STATUS_OVERFLOW, x
            continue
        assert (code, got) == (_STATUS_OK, want), x


def _lane_pairs() -> tuple[np.ndarray, np.ndarray]:
    """FP32 lane pairs: random, every pairing of the edges (NaN payloads on
    both sides, infinities of both signs, signed zeros)."""
    edges = widen(edge_bits(1))
    a = np.repeat(edges, len(edges))
    b = np.tile(edges, len(edges))
    ra = widen(random_bits(1 << 16, SEED + 6))
    rb = widen(random_bits(1 << 16, SEED + 7))
    return np.concatenate([a, ra]), np.concatenate([b, rb])


@pytest.mark.parametrize("op", ["add", "sub", "mul", "max"])
def test_lane_arithmetic_matches_the_codec(op):
    codec = codec_for(ElementFormat.FP32)
    a, b = _lane_pairs()
    want = getattr(codec, "mult" if op == "mul" else op)(a, b)
    got = _native_lanes(op, a, b)
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))


def test_lanes_of_unequal_length_are_refused_not_truncated():
    with pytest.raises(ValueError, match="differ in length: 16 and 8 bytes"):
        _native_lanes("add", [1.0, 2.0], [1.0])


@pytest.mark.parametrize(
    "call",
    [
        lambda native: native.numerics_widen(b"\0" * 6),
        lambda native: native.numerics_narrow(b"\0" * 12),
        lambda native: native.numerics_pack_f32(b"\0" * 9),
        lambda native: native.numerics_activation(0, b"\0" * 7, 1.0, 0.0, 0.0),
        lambda native: native.numerics_aaq_activation(0, b"\0" * 7),
        lambda native: native.nx8_dynamic_scores(b"\0" * 15, 8, None),
    ],
    ids=["widen", "narrow", "pack_f32", "activation", "aaq_activation", "dynamic_scores"],
)
def test_a_buffer_of_part_elements_is_refused_not_truncated(call):
    with pytest.raises(ValueError, match="no whole number of"):
        call(_extension())


# ---------------------------------------------------------------------------
# NX8
# ---------------------------------------------------------------------------

_FORMATS = all_formats()
_SCALES = (0, 1, 2, 3, 63, 64, 126, 127, 128, 129, 191, 192, 252, 253, 254, 255)


def test_every_format_is_covered():
    assert len(_FORMATS) == 64


@pytest.mark.parametrize("fmt", _FORMATS, ids=repr)
def test_decode_matches_python_for_every_code(fmt):
    codes = bytes(range(256))
    for scale in _SCALES:
        for dyn in (0, 1):
            want = np.array([decode_element(c, fmt, scale, dyn) for c in codes])
            got = _native_nx8_decode(codes, fmt, scale, dyn)
            assert np.array_equal(got.view(np.uint64), want.view(np.uint64)), (scale, dyn)
            metadata = metadata_word(scale, dyn) | 0xFE00  # other bits are ignored
            table = _native_nx8_table(fmt, metadata)
            assert np.array_equal(table.view(np.uint64), nx8_table(fmt, metadata).view(np.uint64))


def _encode_both(values, fmt, active):
    try:
        want = encode_row(values, fmt, active)
    except IsaValueError as error:
        with pytest.raises(IsaValueError) as raised:
            _native_nx8_encode_row(values, fmt, active)
        assert str(raised.value) == str(error)
        return
    assert _native_nx8_encode_row(values, fmt, active) == want, (values, fmt, active)


def _rows(rng: np.random.Generator, random_count: int):
    yield from special_rows()
    yield from rounding_rows(rng)
    yield from random_rows(rng, random_count)


@pytest.mark.parametrize("fmt", _FORMATS, ids=repr)
def test_encode_matches_python(fmt):
    rng = np.random.default_rng([SEED, fmt.sign, fmt.exp_format, fmt.num_bits])
    for values in _rows(rng, 24):
        _encode_both(values, fmt, None)
        _encode_both(values, fmt, random_active(rng, len(values)))


def test_encode_errors_match_python():
    fmt = _FORMATS[-1]
    _encode_both([1.0, math.nan], fmt, None)
    _encode_both([1.0] * 129, fmt, None)
    _encode_both([1.0, 2.0], fmt, [True])


@pytest.mark.parametrize("num_bits", range(2, 9))
def test_dynamic_scores_match_python(num_bits):
    rng = np.random.default_rng([SEED, num_bits])
    for values in _rows(rng, 64):
        active = random_active(rng, len(values))
        try:
            want = dynamic_scores(values, num_bits, active)
        except IsaValueError as error:
            with pytest.raises(IsaValueError) as raised:
                _native_nx8_dynamic_scores(values, num_bits, active)
            assert str(raised.value) == str(error), values
            continue
        assert _native_nx8_dynamic_scores(values, num_bits, active) == want, values


def test_dynamic_choice_matches_python_near_its_boundary():
    # Rows of a scale anchor and elements two binades below it, where both
    # sums move: sum(B) - 4 * sum(A) crosses 0 within these rows.
    rng = np.random.default_rng(SEED + 8)
    dynamic = _FORMATS[-1]
    crossings = set()
    for _ in range(400):
        n_a = int(rng.integers(1, 8))
        n_b = int(rng.integers(0, 120))
        values = [1.0 + float(rng.integers(0, 1 << 23)) * 2.0**-23 for _ in range(n_a)]
        values += [(1.0 + float(rng.integers(0, 1 << 23)) * 2.0**-23) / 4 for _ in range(n_b)]
        sum_a, sum_b = dynamic_scores(values)
        crossings.add(sum_b - 4 * sum_a < 0)
        _encode_both(values, dynamic, None)
    assert crossings == {True, False}
