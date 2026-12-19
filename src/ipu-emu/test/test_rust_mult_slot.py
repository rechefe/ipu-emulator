"""The MULT slot on the Rust backend, against the Python one (#348).

Every test makes the same calls on both backends through ``ReferenceModel``
and requires the same results or errors (type and message), the same status
and statistics after each call, and the same state at the end: every
register (``MULT_RES`` among them, bit for bit), the fault flags. The Python
backend is the reference.
"""

from __future__ import annotations

import random
import struct
from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import CrContentError
from ipu_emu.isa_alias_spec import SCALAR_MULT_OPERANDS, VECTOR_IDENTITY_MULTS
from ipu_emu.reference import (
    ConfigurationError,
    DebugAction,
    NotYetPortedError,
    ReferenceModel,
)
from ipu_isa.cr_halves import MaskType, constant, ds, pack_halves, qf
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.nx8 import Nx8Format
from ipu_isa.registers import REGISTER_DEFINITIONS
from ipu_isa.slots import Slot
from ipu_isa.view import isa

BACKENDS = ("python", "rust")

#: A model call, made on each backend in turn.
Call = Callable[[ReferenceModel], Any]

CONTINUE = DebugAction.CONTINUE


def _outcome(call: Call, model: ReferenceModel) -> tuple[str, Any]:
    try:
        result = call(model)
    except (ConfigurationError, NotYetPortedError) as error:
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
        "registers": registers,
    }


def _same(*calls: Call, fmt: ElementFormat = ElementFormat.NX8) -> list[tuple[str, Any]]:
    """Make each call on both backends; require the same outcomes, status,
    statistics and final state. Returns the Python outcomes."""
    models = {name: ReferenceModel(fmt, backend=name) for name in BACKENDS}
    outcomes = []
    for call in calls:
        python, rust = (_outcome(call, models[name]) for name in BACKENDS)
        assert rust == python, call
        for name in ("status", "stats"):
            assert _read(models["rust"], name) == _read(models["python"], name), call
        outcomes.append(python)
    assert _state(models["rust"]) == _state(models["python"])
    return outcomes


def _read(model: ReferenceModel, name: str) -> Any:
    value = getattr(model, name)
    return value() if callable(value) else value


def _setup(call: Call) -> Call:
    """*call*, which must succeed: a refused setup step fails the test rather
    than passing as an outcome both backends share."""

    def made(model: ReferenceModel) -> Any:
        try:
            return call(model)
        except ConfigurationError as error:
            raise AssertionError(f"setup refused: {error}") from error

    return made


def _load(source: str) -> Call:
    return _setup(lambda model: model.load_program(assemble(source)))


def _run(model: ReferenceModel) -> Any:
    return model.run()


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _debug_run(model: ReferenceModel) -> Any:
    return model.debug_run(lambda _model, _cycles: CONTINUE)


def _snapshot(model: ReferenceModel) -> Any:
    """The whole state, as an outcome: compared after each word."""
    return repr(_state(model))


def _cr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("cr", value, index))


def _lr(index: int, value: int) -> Call:
    return _setup(lambda model: model.write_register("lr", value & 0xFFFFFFFF, index))


def _bank(name: str, index: int, data: bytes) -> Call:
    return _setup(lambda model: model.write_register(name, data, index))


def _floats(rng: random.Random, count: int) -> bytes:
    """FP32 elements: mostly ordinary values, some raw bit patterns (NaNs with
    payloads, infinities, subnormals among them), some exact ones."""
    out = bytearray()
    for _ in range(count):
        pick = rng.random()
        if pick < 0.6:
            out += struct.pack("<f", rng.uniform(-8.0, 8.0))
        elif pick < 0.7:
            out += struct.pack("<f", rng.choice([1.0, -0.0, 0.0, float("inf"), -float("inf")]))
        else:
            out += rng.randbytes(4)
    return bytes(out)


def _operands(rng: random.Random) -> list[Call]:
    """Random R0, R1, R_CYCLIC (both widths), their metadata and R_MASK."""
    calls = [
        _bank("r", 0, rng.randbytes(128)),
        _bank("r", 1, rng.randbytes(128)),
        _bank("r_wide_debug", 0, _floats(rng, 128)),
        _bank("r_wide_debug", 1, _floats(rng, 128)),
        _bank("r_cyclic", 0, rng.randbytes(512)),
        _bank("r_cyclic_wide_debug", 0, _floats(rng, 512)),
        _bank("r_mask", 0, rng.randbytes(128)),
    ]
    calls += [_bank("r_meta", i, rng.randbytes(2)) for i in range(2)]
    calls += [_bank("r_cyclic_meta", i, rng.randbytes(2)) for i in range(4)]
    return calls


#: Every MULT instruction, each with several operand mixes: LR and CR
#: scalars, CR1 (1.0, an identity lane) and CR0, both DS halves, every mask
#: slot and mask shifts past the clamp in both directions.
EVERY_MULT = """\
MULT.RC.VV LR0 R0 0 LR2 CR15.L CR14.L;;
MULT.RC.VV LR1 R1 3 LR3 CR15.H CR14.L;;
MULT.RC.VE LR0 LR4 1 LR2 CR15.L CR14.L;;
MULT.RC.VE LR1 CR3 2 LR3 CR15.H CR14.L;;
MULT.RC.VE LR6 CR1 7 LR5 CR13.L CR14.L;;
MULT.RC.VS LR0 7 LR5 CR13.L CR14.L;;
MULT.RC.VS LR6 4 LR7 CR13.H CR14.L;;
MULT.VE LR4 CR3 4 LR2 CR15.L CR14.L;;
MULT.VE LR1 CR1 0 LR5 CR13.H CR14.L;;
MULT.EE LR4 CR3 5 LR3 CR15.L CR14.L;;
MULT.EE LR0 CR0 6 LR7 CR13.L CR14.L;;
MULT.EE LR6 CR1 1 LR2 CR15.H CR14.L;;
NOP;;
HALT;;
"""

#: QF halves: a signed static format, an unsigned narrow one, a dynamic one.
QFS = (
    qf(Nx8Format(sign=1, exp_format=4, num_bits=8)),
    qf(Nx8Format(sign=0, exp_format=2, num_bits=5)),
    qf(Nx8Format(sign=1, exp_format=1, num_bits=8, dynamic=True)),
)

#: DS pairs (CR15, CR13): every partition count, every padding and partial
#: groups.
SHAPES = (
    (
        pack_halves(ds(), ds(100, 1, mask_type=MaskType.POS_INF)),
        pack_halves(ds(30, 4, 3, MaskType.NEG_INF), ds(16, 8, 5)),
    ),
    (
        pack_halves(ds(64, 2, 1, MaskType.NEG_INF), ds(7, 8, 8, MaskType.POS_INF)),
        pack_halves(ds(0, 2), ds(32, 4, 2, MaskType.POS_INF)),
    ),
)


def _program_calls(seed: int, qf_half: int, shapes: tuple[int, int]) -> list[Call]:
    rng = random.Random(seed)
    calls = _operands(rng)
    calls += [
        _cr(15, shapes[0]),
        _cr(13, shapes[1]),
        _cr(14, qf_half),
        _cr(3, constant(rng.randrange(256), rng.randrange(256), 3)),
        _lr(0, 500),  # the RC window wraps past element 511
        _lr(1, rng.getrandbits(32)),
        _lr(2, 1),
        _lr(3, -2),
        _lr(4, rng.getrandbits(32)),
        _lr(5, -9),  # clamped to -3
        _lr(6, 255),
        _lr(7, 6),  # clamped to 3
    ]
    return calls


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("shapes", SHAPES)
@pytest.mark.parametrize("qf_half", QFS)
def test_every_mult_in_nx8_mode_steps_identically(qf_half, shapes, seed):
    words = EVERY_MULT.count(";;")
    outcomes = _same(
        *_program_calls(seed, qf_half, shapes),
        _load(EVERY_MULT),
        *[call for _ in range(words) for call in (_step, _snapshot)],
    )
    assert all(kind == "returned" for kind, _ in outcomes), outcomes


@pytest.mark.parametrize("seed", [3, 4, 5])
@pytest.mark.parametrize("shapes", SHAPES)
def test_every_mult_in_fp32_mode_steps_identically(shapes, seed):
    words = EVERY_MULT.count(";;")
    outcomes = _same(
        *_program_calls(seed, QFS[0], shapes),
        _load(EVERY_MULT),
        *[call for _ in range(words) for call in (_step, _snapshot)],
        fmt=ElementFormat.FP32,
    )
    assert all(kind == "returned" for kind, _ in outcomes), outcomes


@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
@pytest.mark.parametrize("runner", [_run, _debug_run])
def test_every_mult_runs_identically(fmt, runner):
    outcomes = _same(*_program_calls(7, QFS[0], SHAPES[0]), _load(EVERY_MULT), runner, fmt=fmt)
    assert outcomes[-1][0] == "returned"


@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
def test_a_mult_reads_the_vectors_a_load_in_its_word_wrote_at_cycle_start(fmt):
    """LOAD retires before MULT; MULT still multiplies the operands the word
    started with, and reads the LRs the word's LR slot wrote."""
    row_bytes = 128 if fmt is ElementFormat.NX8 else 512
    rng = random.Random(11)

    data = rng.randbytes(8 * row_bytes)
    words = [rng.getrandbits(16) for _ in range(0, 8 * row_bytes, 128)]

    def rows(model: ReferenceModel) -> None:
        model.write_xmem(0, data)
        for unit, word in zip(range(0, 8 * row_bytes, 128), words, strict=True):
            model.write_xmem_metadata(unit, word)

    source = """\
LD.MULT R0 LR0 CR3; MULT.RC.VV LR1 R0 0 LR2 CR15.L CR14.L;;
LD.MULT.CYCLIC LR0 CR3 LR1; MULT.RC.VS LR1 0 LR2 CR15.L CR14.L;;
LD.MASK LR0 CR4; MULT.VE LR2 CR1 0 LR2 CR15.L CR14.L;;
SET LR2 CR5; MULT.EE LR2 CR1 0 LR2 CR15.L CR14.L;;
HALT;;
"""
    _same(
        *_operands(rng),
        _setup(rows),
        _cr(3, 1),
        _cr(4, 2),
        _cr(5, 0xFFFFFFFF),
        _cr(14, QFS[0]),
        _lr(1, 128),
        _lr(2, 1),
        _load(source),
        *[_step, _snapshot] * 5,
        fmt=fmt,
    )


# -- CR contents the check phase refuses -----------------------------------------

_BAD_DS = (
    ds() & ~0xF000,  # no valid partitions
    ds(64, 2) | 0x00FF,  # more elements than a group holds
    ds() | 0x0C00,  # mask type NaN
)

_BAD_QF = (
    0x2148,  # dynamic field 2
    qf(Nx8Format(sign=1, exp_format=4, num_bits=8)) & ~0x000F,  # 0 bits
    0x0177,  # fe + sign past num_bits
)

_BAD_CONSTANT = (
    constant(3, 0, 4) & ~0x000F_0000,  # fe 0
    constant(3, 0, 4) | 0x0080_0000,  # sign 8
)


def _refusals(source: str, *presets: Call, fmt: ElementFormat) -> list[tuple[str, Any]]:
    """Run *source* to its refused word every way the API can, from presets
    that make every other operand valid."""
    return _same(
        _cr(15, ds()),
        _cr(14, QFS[0]),
        _cr(3, constant(0x38, 0, 4)),
        _lr(5, 9),
        *presets,
        _load(source),
        _step,
        _step,
        _snapshot,
        _run,
        _debug_run,
        _snapshot,
        lambda m: m.run(max_cycles=1),
        fmt=fmt,
    )


@pytest.mark.parametrize("bad", _BAD_DS)
@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
def test_an_invalid_ds_half_is_refused_identically(bad, fmt):
    outcomes = _refusals(
        "INC LR0 1;;\nINC LR5 1; MULT.RC.VS LR0 0 LR2 CR15.H CR14.L;;\nHALT;;",
        _cr(15, pack_halves(ds(), bad)),
        fmt=fmt,
    )
    assert outcomes[-6][0] == CrContentError.__name__
    assert "DS half" in outcomes[-6][1]


@pytest.mark.parametrize("bad", _BAD_QF)
@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
def test_an_invalid_qf_half_is_refused_in_nx8_mode_only(bad, fmt):
    outcomes = _refusals(
        "INC LR0 1;;\nINC LR5 1; MULT.VE LR0 CR3 0 LR2 CR15.L CR14.H;;\nHALT;;",
        _cr(14, pack_halves(QFS[0], bad)),
        fmt=fmt,
    )
    refused = fmt is ElementFormat.NX8
    assert (outcomes[-6][0] == CrContentError.__name__) is refused


@pytest.mark.parametrize("bad", _BAD_CONSTANT)
@pytest.mark.parametrize(
    "instruction",
    [
        "MULT.RC.VE LR0 CR3 0 LR2 CR15.L CR14.L",
        "MULT.VE LR0 CR3 0 LR2 CR15.L CR14.L",
        "MULT.EE LR0 CR3 0 LR2 CR15.L CR14.L",
    ],
)
@pytest.mark.parametrize("fmt", [ElementFormat.NX8, ElementFormat.FP32])
def test_an_invalid_constant_is_refused_in_nx8_mode_only(bad, instruction, fmt):
    outcomes = _refusals(f"INC LR0 1;;\nINC LR5 1; {instruction};;\nHALT;;", _cr(3, bad), fmt=fmt)
    refused = fmt is ElementFormat.NX8
    assert (outcomes[-6][0] == CrContentError.__name__) is refused


@pytest.mark.parametrize("scalar", ["CR0", "CR1", "LR3"])
def test_cr0_cr1_and_an_lr_scalar_are_never_refused(scalar):
    outcomes = _refusals(
        f"INC LR0 1;;\nMULT.RC.VE LR0 {scalar} 0 LR2 CR15.L CR14.L;;\nHALT;;",
        _lr(3, 0xFFFF_FFFF),
        fmt=ElementFormat.NX8,
    )
    assert CrContentError.__name__ not in {kind for kind, _ in outcomes}, outcomes


def test_a_refusal_wins_over_a_load_fault_in_its_word():
    outcomes = _same(
        _cr(15, pack_halves(ds(), _BAD_DS[0])),
        _cr(3, 1 << 20),
        _load("LD.MULT R0 LR0 CR3; MULT.RC.VS LR0 0 LR2 CR15.H CR14.L;;\nHALT;;"),
        _step,
        _snapshot,
        _run,
    )
    assert outcomes[3][0] == CrContentError.__name__


def test_a_load_fault_stops_a_word_with_a_valid_mult():
    _same(
        _cr(14, QFS[0]),
        _cr(3, 1 << 20),
        _load("LD.MULT R0 LR0 CR3; MULT.RC.VS LR0 0 LR2 CR15.L CR14.L;;\nHALT;;"),
        _run,
        lambda m: m.status.fault is FaultId.F6,
    )


# -- identity lanes ------------------------------------------------------------------


def _identity_lanes(model: ReferenceModel) -> int:
    return model.stats().mult_identity_lane_ops


#: Each MULT instruction with CR1 (1.0) wherever it takes a CR scalar.
IDENTITY_PROBES = {
    "MULT.RC.VV": "MULT.RC.VV LR0 R0 0 LR0 CR15.L CR14.L",
    "MULT.RC.VE": "MULT.RC.VE LR0 CR1 0 LR0 CR15.L CR14.L",
    "MULT.RC.VS": "MULT.RC.VS LR0 0 LR0 CR15.L CR14.L",
    "MULT.VE": "MULT.VE LR0 CR1 0 LR0 CR15.L CR14.L",
    "MULT.EE": "MULT.EE LR0 CR1 0 LR0 CR15.L CR14.L",
}


def test_every_mult_instruction_has_an_identity_probe():
    names = {i.mnemonic for i in isa().instructions(Slot.MULT)} - {"NOP"}
    assert set(IDENTITY_PROBES) == names


@pytest.mark.parametrize("name", sorted(IDENTITY_PROBES))
def test_a_cr_scalar_of_one_counts_identity_lanes_exactly_for_the_scalar_mults(name):
    """The Rust handlers' identity operands are Python's
    ``SCALAR_MULT_OPERANDS``: a CR1 scalar counts identity lanes in exactly
    those instructions, on both backends."""
    outcomes = _same(
        _cr(14, QFS[0]), _load(f"{IDENTITY_PROBES[name]};;\nHALT;;"), _run, _identity_lanes
    )
    assert (outcomes[-1][1] > 0) is (name in SCALAR_MULT_OPERANDS)


@pytest.mark.parametrize("name", sorted(SCALAR_MULT_OPERANDS))
def test_any_cr_holding_one_counts_identity_lanes(name):
    """Not only CR1: any CR whose constant is 1.0 (here FP32 1.0 in CR7)."""
    source = IDENTITY_PROBES[name].replace("CR1 ", "CR7 ")
    outcomes = _same(
        _cr(7, 0x3F80_0000),
        _load(f"{source};;\nHALT;;"),
        _run,
        _identity_lanes,
        fmt=ElementFormat.FP32,
    )
    assert outcomes[-1][1] == 128


@pytest.mark.parametrize("name", sorted(VECTOR_IDENTITY_MULTS))
def test_a_loaded_row_of_ones_counts_no_identity_lanes(name):
    """Python counts a vector of ones as an identity only through ONES
    provenance (``IpuState.write_constant_ones``), which the reference API
    cannot set; a row of 1.0s loaded from XMEM is a real multiply on both
    backends. If the API ever gains that provenance, this test fails and the
    Rust port must follow (``slots/mult.rs``, ``is_one``)."""
    ones = struct.pack("<f", 1.0) * 128
    source = f"""\
LD.MULT R0 LR0 CR3;;
LD.MULT.CYCLIC LR0 CR3 LR0;;
{IDENTITY_PROBES[name].replace("CR1 ", "LR0 ")};;
HALT;;
"""
    outcomes = _same(
        _setup(lambda m: m.write_xmem(0, ones)),
        _load(source),
        _run,
        lambda m: m.read_register("r_wide_debug", 0) == ones,
        _identity_lanes,
        fmt=ElementFormat.FP32,
    )
    assert outcomes[-2] == ("returned", True)
    assert outcomes[-1] == ("returned", 0)
