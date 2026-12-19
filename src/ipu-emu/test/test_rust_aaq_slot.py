"""The AAQ and AAQ_EXACT slots on the Rust backend, against the Python ones (#350).

``LD.LUT``, ``ACTIVATE.QUANTIZE`` and ``ACTIVATE.EXACT`` run on both backends
through ``ReferenceModel``. Each test makes the same calls on both and
requires the same results or errors (type and message), the same status,
statistics and sticky arithmetic flags after each call, the same registers
(the LUT image included) at the end, and the same stored row and metadata,
compared as bytes. The Python backend is the reference.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import EmulatorError
from ipu_emu.reference import AliasProfile, ConfigurationError, ReferenceModel
from ipu_isa.activations import AAQ_ACTIVATION_FN_NAMES, ACTIVATION_FN_NAMES
from ipu_isa.cr_halves import ds, pack_halves, qf
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.lut import lut_image
from ipu_isa.nx8 import Nx8Format
from ipu_isa.registers import REGISTER_DEFINITIONS

BACKENDS = ("python", "rust")

#: A model call, made on each backend in turn.
Call = Callable[[ReferenceModel], Any]

LANES = 128
FORMATS = [ElementFormat.NX8, ElementFormat.FP32]
ROW_BYTES = {ElementFormat.NX8: 128, ElementFormat.FP32: 512}

#: The row ACTIVATE.* stores at (CR2 holds it; LR0 is 0).
OUT_ROW = 40

E4 = Nx8Format(sign=1, exp_format=4, num_bits=8)
QF_FORMATS = [
    E4,
    Nx8Format(sign=1, exp_format=1, num_bits=8),
    Nx8Format(sign=0, exp_format=2, num_bits=6),
    Nx8Format(sign=1, exp_format=0, num_bits=8, dynamic=True),
]

#: FP32 bit patterns: zeros of both signs, the largest finite values,
#: subnormals, values past every activation's range and ordinary values.
FINITE_SPECIALS = (
    0x00000000,
    0x80000000,
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x00000001,
    0x807FFFFF,
    0x3F800000,
    0xC0490FDB,
    0x4B800001,
    0x33D6BF95,
    0x42C80000,  # 100
    0xC2C80000,  # -100
    0x43480000,  # 200: exp2 past FP32
)
#: Infinities and NaNs with payloads of both signs.
NON_FINITE = (0x7F800000, 0xFF800000, 0x7FC00001, 0xFFC12345, 0x7F800ABC)


def _lanes(words: list[int]) -> bytes:
    return b"".join(struct.pack("<I", word) for word in words)


def _values(seed: int, specials: tuple[int, ...] = FINITE_SPECIALS) -> bytes:
    """128 FP32 lanes: *specials*, and ordinary values of both signs between them."""
    words = []
    for lane in range(LANES):
        if (lane + seed) % 4 == 0:
            words.append(specials[(lane * 7 + seed) % len(specials)])
        else:
            value = ((lane * 37 + seed * 11) % 201 - 100) * 0.043 + seed * 0.5
            words.append(struct.unpack("<I", struct.pack("<f", value))[0])
    return _lanes(words)


def _ordinary(seed: int) -> bytes:
    """128 FP32 lanes inside every activation's range."""
    return _lanes(
        [
            struct.unpack("<I", struct.pack("<f", ((lane * 13 + seed) % 97 - 48) / 8))[0]
            for lane in range(LANES)
        ]
    )


def _outcome(call: Call, model: ReferenceModel) -> tuple[str, Any]:
    try:
        result = call(model)
    except (ConfigurationError, EmulatorError, OverflowError) as error:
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


def _same(*calls: Call, fmt: ElementFormat = ElementFormat.NX8) -> list[tuple[str, Any]]:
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


def _acc(data: bytes) -> Call:
    return _setup(lambda model: model.write_register("r_acc", data))


def _cr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("cr", value, index))


def _lr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("lr", value, index))


def _halves(valid: int = LANES, fmt: Nx8Format = E4, *, partitions: int = 1) -> list[Call]:
    """CR15.L the DS (*valid* elements in *partitions* groups), CR14.L the
    QF of *fmt*, CR2 the output row."""
    return [
        _cr(15, pack_halves(ds(valid, partitions))),
        _cr(14, pack_halves(qf(fmt))),
        _cr(2, OUT_ROW),
    ]


def _stored(fmt: ElementFormat, row: int = OUT_ROW) -> Call:
    """The stored row's bytes and its metadata word."""
    size = ROW_BYTES[fmt]
    return lambda model: (model.read_xmem(row * size, size), model.read_xmem_metadata(row * size))


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _run(model: ReferenceModel) -> Any:
    return model.run()


QUANTIZE = "ACTIVATE.QUANTIZE {} CR15.L CR14.L CR2 LR0 ;;\nHALT ;;\n"
EXACT = "ACTIVATE.EXACT {} CR15.L CR2 LR0 ;;\nHALT ;;\n"


# -- ACTIVATE.QUANTIZE ---------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("valid", [1, 77, 128])
@pytest.mark.parametrize("function", AAQ_ACTIVATION_FN_NAMES)
def test_each_quantize_function_stores_the_same_row(function, valid, fmt):
    _same(
        _load(QUANTIZE.format(function)),
        *_halves(valid),
        _acc(_ordinary(valid)),
        _step,
        _step,
        _stored(fmt),
        fmt=fmt,
    )


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("specials", [FINITE_SPECIALS, NON_FINITE], ids=["finite", "non-finite"])
@pytest.mark.parametrize("function", AAQ_ACTIVATION_FN_NAMES)
def test_each_quantize_function_on_special_lanes(function, specials, fmt):
    """Saturation, NaN refusals and exp2 of a positive input, as Python."""
    _same(
        _load(QUANTIZE.format(function)),
        *_halves(),
        _acc(_values(3, specials)),
        _run,
        _stored(fmt),
        fmt=fmt,
    )


@pytest.mark.parametrize("nx8", QF_FORMATS, ids=str)
def test_every_qf_format_quantizes_alike(nx8):
    _same(
        _load(QUANTIZE.format("identity")),
        *_halves(20, nx8, partitions=4),
        _acc(_values(5)),
        _run,
        _stored(ElementFormat.NX8),
    )


def test_an_invalid_qf_is_refused_in_the_check_phase_and_the_lr_write_undone():
    outcomes = _same(
        _load("SET LR5 CR3 ; " + QUANTIZE.format("identity")),
        _cr(2, OUT_ROW),
        _cr(3, 9),
        _cr(14, 0x0140),
        _step,
        _stored(ElementFormat.NX8),
    )
    assert outcomes[4][0] == "CrContentError"


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_row_outside_xmem_faults_f6(fmt):
    _same(_load(QUANTIZE.format("relu")), *_halves(), _cr(2, 1 << 30), _run, fmt=fmt)


def test_quantize_sees_the_same_words_r_acc_and_lr_writes():
    _same(
        _load(
            "INC LR0 1 ; AGG.SUM.FIRST LR1 CR15.L ; "
            "ACTIVATE.QUANTIZE relu CR15.L CR14.L CR2 LR0 ;;\nHALT ;;\n"
        ),
        *_halves(),
        _acc(_ordinary(1)),
        _setup(lambda model: model.write_register("mult_res", _ordinary(2))),
        _run,
        _stored(ElementFormat.NX8, OUT_ROW + 1),
    )


# -- ACTIVATE.EXACT ------------------------------------------------------------


@pytest.mark.parametrize("valid", [1, 128])
@pytest.mark.parametrize("function", ACTIVATION_FN_NAMES)
def test_each_exact_function_stores_the_same_fp32_row(function, valid):
    _same(
        _load(EXACT.format(function)),
        *_halves(valid),
        _acc(_ordinary(valid)),
        _run,
        _stored(ElementFormat.FP32),
        fmt=ElementFormat.FP32,
    )


@pytest.mark.parametrize("specials", [FINITE_SPECIALS, NON_FINITE], ids=["finite", "non-finite"])
@pytest.mark.parametrize("function", ACTIVATION_FN_NAMES)
def test_each_exact_function_on_special_lanes(function, specials):
    """A result past FP32's range raises OverflowError and stores nothing."""
    _same(
        _load(EXACT.format(function)),
        *_halves(),
        _acc(_values(7, specials)),
        _run,
        _stored(ElementFormat.FP32),
        fmt=ElementFormat.FP32,
    )


def test_an_exact_overflow_raises_overflow_error_and_writes_nothing():
    outcomes = _same(
        _load(EXACT.format("exp2")),
        *_halves(),
        _acc(_lanes([0x43480000] * LANES)),  # 200
        _step,
        _stored(ElementFormat.FP32),
        fmt=ElementFormat.FP32,
    )
    assert outcomes[5][0] == "OverflowError"
    assert outcomes[6][1] == (bytes(512), 0)


def test_an_exact_program_is_refused_in_nx8_mode_on_load_and_reset():
    program = assemble(EXACT.format("relu"))
    outcomes = _same(
        lambda model: model.load_program(program),
        lambda model: model.reset(ElementFormat.FP32),
        lambda model: model.load_program(program),
        lambda model: model.reset(ElementFormat.NX8),
    )
    assert [kind for kind, _ in outcomes] == [
        "ConfigurationError",
        "returned",
        "returned",
        "ConfigurationError",
    ]


def test_an_oversized_exact_program_is_refused_for_its_size_before_the_mode_check():
    # Two words repeated INST_MEM_WORDS times: past IMEM, and FP32-only in NX8.
    program = assemble(EXACT.format("relu")) * INST_MEM_WORDS
    (outcome,) = _same(lambda model: model.load_program(program))
    assert outcome == (
        "ConfigurationError",
        f"Program too large: {2 * INST_MEM_WORDS} instructions (max {INST_MEM_WORDS})",
    )


# -- LD.LUT --------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
def test_five_lut_loads_fill_the_same_image(fmt):
    rows = lut_image(lambda x: 2.0 * x, 0, 2)
    size = ROW_BYTES[fmt]
    source = "".join(f"LD.LUT {k} CR3 LR{k} ;;\n" for k in range(5)) + "HALT ;;\n"
    _same(
        _load(source),
        _cr(3, 10),
        *[_lr(k, k) for k in range(5)],
        *[
            _setup(lambda model, k=k, row=row: model.write_xmem((10 + k) * size, row))
            for k, row in enumerate(rows)
        ],
        _run,
        fmt=fmt,
    )


def test_a_lut_load_outside_xmem_faults_f6():
    _same(_load("LD.LUT 2 CR3 LR0 ;;\nHALT ;;\n"), _cr(3, 1 << 30), _run)


# -- observers and the alias profile -------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_stored_row_is_reported_to_the_write_and_access_observers(fmt):
    heard: dict[int, list[Any]] = {}

    def observe(model: ReferenceModel) -> None:
        log = heard.setdefault(id(model), [])
        model.observe_xmem_writes(lambda address, size: log.append(("write", address, size)))
        model.observe_xmem_accesses(lambda access: log.append(("access", repr(access))))

    _same(
        _setup(observe),
        _load(QUANTIZE.format("relu") + "LD.LUT 0 CR3 LR0 ;;\nHALT ;;\n"),
        *_halves(),
        _acc(_ordinary(4)),
        _setup(lambda model: model.write_xmem(0, b"\1\2\3")),
        _run,
        lambda model: heard[id(model)],
        fmt=fmt,
    )


def _profiled(fmt: ElementFormat, *calls: Call) -> dict[str, Any]:
    reports = []
    for backend in BACKENDS:
        model = ReferenceModel(fmt, backend=backend)
        profile = AliasProfile(metadata={"kernel": "test"})
        model.attach_alias_profile(profile)
        for call in calls:
            _outcome(call, model)
        reports.append(profile.to_dict())
    assert reports[1] == reports[0]
    return reports[0]


MULT_ACC_AAQ = """SET LR1 CR4 ;;
loop:
LD.MULT R0 LR2 CR0 ; INC LR2 1 ;;
MULT.VE LR2 CR1 0 LR2 CR15.L CR14.L ; ACC.ADD ;;
ACC.ADD.FIRST ; ACTIVATE.QUANTIZE relu CR15.L CR14.L CR2 LR0 ; INC LR0 1 ;;
BLT.S LR0 LR1 loop ;;
HALT ;;"""


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_mult_acc_aaq_loop_profiles_the_same(fmt):
    report = _profiled(
        fmt,
        _load(MULT_ACC_AAQ),
        *_halves(),
        _cr(4, 3),
        _acc(_ordinary(6)),
        _run,
    )
    assert report["totals"]["cycles"] > 10


def test_an_error_word_and_host_writes_profile_the_same():
    _profiled(
        ElementFormat.FP32,
        _load("INC LR0 1 ;;\n" + EXACT.format("exp2")),
        *_halves(),
        _acc(_lanes([0x43480000] * LANES)),
        _setup(lambda model: model.write_xmem(OUT_ROW * 512, bytes(range(256)) * 2)),
        _run,
        _step,
    )
