"""The ACC slot on the Rust backend, against the Python one (#349).

MULT is not ported yet, so every test sets MULT_RES and R_ACC through host
writes and runs ACC words alone (with LR words where an operand reads an
LR). Each test makes the same calls on both backends through
``ReferenceModel`` and requires the same results or errors (type and
message), the same status and statistics after each call, the same sticky
arithmetic flags, and the same registers at the end. Float results must be
bit-exact: R_ACC is compared as bytes, NaN payloads included. The Python
backend is the reference.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import EmulatorError
from ipu_emu.reference import ConfigurationError, ReferenceModel
from ipu_isa.codec.word import DecodedWord
from ipu_isa.formats import ElementFormat
from ipu_isa.registers import REGISTER_DEFINITIONS

BACKENDS = ("python", "rust")

#: A model call, made on each backend in turn.
Call = Callable[[ReferenceModel], Any]

LANES = 128
FORMATS = [ElementFormat.NX8, ElementFormat.FP32]

#: FP32 bit patterns the lanes cycle through: zeros of both signs, the
#: largest finite values (whose sums overflow), infinities, quiet and
#: signalling NaNs with payloads of both signs, subnormals and ordinary values.
SPECIALS = (
    0x00000000,
    0x80000000,
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x7F800000,
    0xFF800000,
    0x7FC00001,
    0xFFC12345,
    0x7F800ABC,
    0xFF812345,
    0x00000001,
    0x807FFFFF,
    0x3F800000,
    0xC0490FDB,
    0x4B800001,
    0x33D6BF95,
)


def _lanes(words: list[int]) -> bytes:
    return b"".join(struct.pack("<I", word) for word in words)


def _mixed(seed: int) -> bytes:
    """128 FP32 lanes: the specials, and ordinary values between them."""
    words = []
    for lane in range(LANES):
        if (lane + seed) % 3 == 0:
            words.append(SPECIALS[(lane * 7 + seed) % len(SPECIALS)])
        else:
            value = ((lane * 37 + seed * 11) % 201 - 100) * 0.37 + seed
            words.append(struct.unpack("<I", struct.pack("<f", value))[0])
    return _lanes(words)


def _finite(seed: int) -> bytes:
    """128 ordinary FP32 lanes."""
    return _lanes(
        [
            struct.unpack("<I", struct.pack("<f", ((lane * 13 + seed) % 97 - 48) * 1.25))[0]
            for lane in range(LANES)
        ]
    )


def _outcome(call: Call, model: ReferenceModel) -> tuple[str, Any]:
    try:
        result = call(model)
    except (ConfigurationError, EmulatorError) as error:
        return type(error).__name__, str(error)
    return "returned", result.to_json() if hasattr(result, "to_json") else result


def _state(model: ReferenceModel) -> dict[str, Any]:
    registers = {
        (name, index): model.read_register(name, index)
        for name, definition in REGISTER_DEFINITIONS.items()
        for index in range(definition["count"])
    }
    return {
        "status": model.status,
        "stats": model.stats(),
        "fault_flags": model.fault_flags(),
        "arith_flags": model.arith_flags(),
        "registers": registers,
    }


def _same(*calls: Call, fmt: ElementFormat = ElementFormat.FP32) -> list[tuple[str, Any]]:
    """Make each call on both backends; require the same outcomes, status,
    statistics, arithmetic flags and final state. Returns the outcomes."""
    models = {name: ReferenceModel(fmt, backend=name) for name in BACKENDS}
    outcomes = []
    for call in calls:
        python, rust = (_outcome(call, models[name]) for name in BACKENDS)
        assert rust == python, call
        outcomes.append(python)
        for name in ("status", "stats", "arith_flags"):
            assert _read(models["rust"], name) == _read(models["python"], name), call
    assert _state(models["rust"]) == _state(models["python"])
    return outcomes


def _read(model: ReferenceModel, name: str) -> Any:
    value = getattr(model, name)
    return value() if callable(value) else value


def _setup(call: Call) -> Call:
    """*call*, which must succeed."""

    def made(model: ReferenceModel) -> Any:
        try:
            return call(model)
        except ConfigurationError as error:
            raise AssertionError(f"setup refused: {error}") from error

    return made


def _load(source: str) -> Call:
    return _setup(lambda model: model.load_program(assemble(source)))


def _bank(name: str, data: bytes) -> Call:
    return _setup(lambda model: model.write_register(name, data))


def _lr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("lr", value, index))


def _cr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("cr", value, index))


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _run(model: ReferenceModel) -> Any:
    return model.run()


def _ds(valid_elements: int) -> int:
    """A valid DS half: ``valid_elements``, one partition, mask ZERO."""
    return 0x1000 | valid_elements


ACCUMULATES = (
    "ACC.ADD",
    "ACC.ADD.FIRST",
    "ACC.MAX",
    "ACC.MAX.FIRST",
    "ACC.SUB",
    "ACC.SUB.FIRST",
)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mnemonic", ACCUMULATES)
def test_each_accumulate_is_bit_exact_on_special_lanes(mnemonic, fmt):
    _same(
        _load(f"{mnemonic} ;;\n{mnemonic} ;;\nINC LR0 1 ;;\nHALT ;;\n"),
        _bank("mult_res", _mixed(1)),
        _bank("r_acc", _mixed(2)),
        _step,
        _step,
        _step,
        _step,
        fmt=fmt,
    )


@pytest.mark.parametrize("mnemonic", ["ACC.ADD", "ACC.SUB"])
def test_an_overflow_then_a_nan_raise_their_events(mnemonic):
    # MAX + MAX (or MAX - -MAX) rounds to +inf; then +inf + -inf (or
    # +inf - +inf) is NaN.
    huge = 0x7F7FFFFF if mnemonic == "ACC.ADD" else 0xFF7FFFFF
    outcomes = _same(
        _load(f"{mnemonic} ;;\n{mnemonic} ;;\nHALT ;;\n"),
        _bank("r_acc", _lanes([0x7F7FFFFF] * LANES)),
        _bank("mult_res", _lanes([huge] * LANES)),
        _step,
        _step,
    )
    assert outcomes[3][1]["arith_events"] == ["acc_overflow"]
    assert outcomes[4][1]["arith_events"] == []


def test_a_nan_result_raises_its_event():
    outcomes = _same(
        _load("ACC.ADD ;;\nHALT ;;\n"),
        _bank("r_acc", _lanes([0x7F800000] * LANES)),
        _bank("mult_res", _lanes([0xFF800000] * LANES)),
        _step,
    )
    assert outcomes[3][1]["arith_events"] == ["nan_result"]


def test_a_traced_run_carries_each_words_events():
    _same(
        _load("ACC.ADD ;;\nACC.ADD.FIRST ;;\nACC.ADD ;;\nHALT ;;\n"),
        _bank("r_acc", _mixed(3)),
        _bank("mult_res", _mixed(4)),
        _run,
    )


STRIDES = [
    (elements, horizontal, vertical, offset)
    for elements in ("16", "32", "64")
    for horizontal in ("off", "on", "on_inv")
    for vertical in ("off", "on", "on_inv")
    for offset in (0, 1, 2, 3, 6)
]


@pytest.mark.parametrize(("elements", "horizontal", "vertical", "offset"), STRIDES)
def test_every_stride_writes_or_raises_as_python(elements, horizontal, vertical, offset):
    _same(
        _load(f"ACC.STRIDE {elements} {horizontal} {vertical} LR3 ;;\nHALT ;;\n"),
        _bank("mult_res", _mixed(7)),
        _bank("r_acc", _mixed(8)),
        _lr(3, offset),
        _run,
    )


def test_a_stride_past_r_acc_raises_and_writes_nothing():
    outcomes = _same(
        _load("ACC.STRIDE 16 off off LR3 ;;\nHALT ;;\n"),
        _bank("mult_res", _finite(1)),
        _bank("r_acc", _finite(2)),
        _lr(3, 1),
        _step,
        _step,
    )
    assert outcomes[4][0] == "EmulatorError"
    assert "past the end of R_ACC" in outcomes[4][1]


def test_a_stride_reads_its_offset_forwarded_from_the_lr_slot():
    _same(
        _load("INC LR3 2 ; ACC.STRIDE 32 on off LR3 ;;\nHALT ;;\n"),
        _bank("mult_res", _mixed(9)),
        _lr(3, 0),
        _run,
    )


AGGREGATES = ("AGG.SUM.FIRST", "AGG.SUM", "AGG.MAX.FIRST", "AGG.MAX")


@pytest.mark.parametrize("valid", [0, 1, 5, 64, 127, 128])
@pytest.mark.parametrize("mnemonic", AGGREGATES)
def test_each_aggregate_folds_in_lane_order(mnemonic, valid):
    _same(
        _load(f"{mnemonic} LR4 CR7.H ;;\n{mnemonic} LR5 CR7.H ;;\nHALT ;;\n"),
        _bank("mult_res", _mixed(valid)),
        _bank("r_acc", _mixed(valid + 1)),
        _cr(7, _ds(valid) << 16),
        _lr(4, 3),
        _lr(5, 130),
        _step,
        _step,
        _step,
    )


@pytest.mark.parametrize("mnemonic", AGGREGATES)
def test_an_aggregate_of_finite_lanes_matches(mnemonic):
    _same(
        _load(f"{mnemonic} LR4 CR15.L ;;\nHALT ;;\n"),
        _bank("mult_res", _finite(3)),
        _bank("r_acc", _finite(4)),
        _cr(15, _ds(100)),
        _lr(4, 77),
        _run,
    )


@pytest.mark.parametrize("half", [0x0005, 0x0080 | 0x1100, 0x0C00 | 0x1001])
def test_an_invalid_ds_raises_in_the_check_phase(half):
    outcomes = _same(
        _load("INC LR1 9 ; AGG.SUM LR4 CR2.L ;;\nHALT ;;\n"),
        _cr(2, half),
        _step,
        _step,
    )
    assert outcomes[2][0] == "CrContentError"


def _reshape(mask_code: int) -> Call:
    """``ACC.RESHAPE LRD0 LRD2`` with reshape_mask code *mask_code*, which
    may be one the assembler refuses (24 to 31: no LR)."""
    words = assemble("INC LR9 1 ; ACC.RESHAPE LRD0 LRD2 LR15 ;;\nHALT ;;\n")
    word = DecodedWord.from_word(words[0])
    (field,) = (name for name, value in word.items() if "acc" in name and value == 23)
    word[field] = mask_code
    words[0] = word.to_word()
    return _setup(lambda model: model.load_program(words))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mask", [0, 3, 7, 8, 19, 23, 24, 27, 31])
def test_reshape_scatters_raw_words(mask, fmt):
    """Masks 0 to 7 are immediates, 8 to 23 name LR0 to LR15 (LR11: 2, LR15:
    9, an F-5), and 24 to 31 name no LR: a RegisterIndexError."""
    outcomes = _same(
        _reshape(mask),
        _bank("mult_res", _mixed(11)),
        _bank("r_acc", _mixed(12)),
        _lr(0, 0x7F030201),
        _lr(1, 0x05100C40),
        _lr(2, 0x00102030),
        _lr(3, 0x04050607),
        _lr(11, 2),
        _lr(15, 0x9),
        _step,
        _step,
        fmt=fmt,
    )
    if mask >= 24:
        assert outcomes[9][0] == "RegisterIndexError", outcomes[9]


def test_a_reshape_index_past_the_last_lane_faults_f5():
    _same(
        _load("ACC.RESHAPE LRD0 LRD2 0 ;;\nHALT ;;\n"),
        _lr(2, 0x80),
        _run,
    )
