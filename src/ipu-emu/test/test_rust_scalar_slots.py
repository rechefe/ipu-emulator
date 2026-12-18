"""The LR, COND and BREAK slots, the faults, the flags and the host's register
and IMEM access on the Rust backend, against the Python one (#346).

Every test makes the same calls on both backends through ``ReferenceModel``
and requires the same results or errors, the same status and statistics after
each call, and the same state at the end: every register, the fault enables
and flags and the arithmetic flags. The Python backend is the reference.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.reference import (
    ConfigurationError,
    NotYetPortedError,
    ReferenceModel,
    RunState,
)
from ipu_isa.codec.word import DecodedWord, opcode_field
from ipu_isa.faults import FaultId
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.registers import REGISTER_DEFINITIONS
from ipu_isa.slots import Slot
from ipu_isa.view import isa

BACKENDS = ("python", "rust")

#: A model call, made on each backend in turn.
Call = Callable[[ReferenceModel], Any]


def _outcome(call: Call, model: ReferenceModel) -> tuple[str, Any]:
    try:
        result = call(model)
    except (ConfigurationError, NotYetPortedError) as error:
        return type(error).__name__, str(error)
    return "returned", result.to_json() if hasattr(result, "to_json") else result


def _state(model: ReferenceModel) -> dict[str, Any]:
    """Everything the API reads back."""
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
        "fault_enabled": {fault: model.fault_enabled(fault) for fault in FaultId},
        "registers": registers,
        "trace_header": model.trace_header(),
    }


def _same(program: str | list[int] | None, *calls: Call) -> list[tuple[str, Any]]:
    """Load *program* on both backends, make each call on both, and require
    the same outcome and the same state after each. Returns the outcomes."""
    words = assemble(program) if isinstance(program, str) else program
    models = [ReferenceModel(backend=name) for name in BACKENDS]
    if words is not None:
        for model in models:
            model.load_program(words)
    assert _state(models[1]) == _state(models[0])
    outcomes = []
    for call in calls:
        python, rust = (_outcome(call, model) for model in models)
        assert rust == python, call
        assert _state(models[1]) == _state(models[0]), call
        outcomes.append(python)
    return outcomes


def _write(name: str, value: int | bytes, index: int) -> Call:
    return lambda model: model.write_register(name, value, index)


def _read(name: str, index: int) -> Call:
    return lambda model: model.read_register(name, index)


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _run(max_cycles: int | None = None) -> Call:
    return lambda model: model.run(max_cycles)


def _steps(count: int) -> list[Call]:
    return [_step] * count


# -- LR ------------------------------------------------------------------------

#: CRs with values that wrap, sign-extend and saturate.
_CRS = [
    _write("cr", 0x7FFF_FFF0, 2),
    _write("cr", 0xFFFF_FFFF, 3),
    _write("cr", 0x8001_7FFE, 4),  # HIGH half negative, LOW half positive
    _write("cr", 0x0000_80FF, 5),  # LOW half negative; low byte 0xFF
    _write("cr", 0x0000_0040, 6),
]

_LR_PROGRAMS = [
    "SET LR0 CR2 ; SET LR1 CR4.H ; SET LR2 CR5.L ;;",
    "SET LR0 CR2 ;;\nADD LR1 LR0 CR3 ; SUB LR2 LR0 CR4.H ; ADD LR3 LR0 CR5.L ;;",
    "SET LR0 CR3 ;;\nINC LR0 7 ; DEC LR1 3 ;;\nINC LR0 1 ;;",
    "SET LR0 CR2 ; SET LR1 CR6 ;;\nINC.MODP2 LR0 LR1 4 ;;\nINC.MODP2 LR1 CR3 9 ;;",
    "SET LR2 CR5 ; SET LR3 CR2 ;;\nADDBI LRD2 5 ;;\nADDBI LRD2 200 ;;\nADDB LRD2 CR5 ;;",
    "SET LR4 CR6 ;;\nADDB LRD4 CR4.H ; ADDB LRD0 LR4 ; SET LR6 CR3 ;;",
    # Every source is read at cycle start: the second word sees LR0's old value.
    "SET LR0 CR2 ;;\nSET LR0 CR3 ; ADD LR1 LR0 CR6 ; INC LR2 1 ;;",
]


@pytest.mark.parametrize("program", _LR_PROGRAMS)
def test_lr_arithmetic_steps_identically(program):
    words = assemble(program + "\nHALT ;;")
    outcomes = _same(words, *_CRS, *_steps(len(words) + 1))
    records = [value for kind, value in outcomes[len(_CRS) :] if kind == "returned"]
    assert records[-1]["outcome"] == "halt"
    assert any(record["reg_writes"] for record in records)  # the reference wrote LRs


_HAND_COMPUTED = [
    # CR5 = 0x80FF: lanes FF 80 00 00 + (200 - 256 = -56) -> C7 48 00 00 (clamped at 0).
    ("SET LR2 CR5 ; SET LR3 CR5 ;;\nADDBI LRD2 200 ;;", {2: 0x48C7, 3: 0x48C7}),
    # (14 + 5) mod 2^(3 + 1) = 3.
    ("SET LR0 CR7 ; SET LR1 CR8 ;;\nINC.MODP2 LR0 LR1 3 ;;", {0: 3, 1: 5}),
    # uint32 wrap: 0x7FFF_FFF0 + 0xFFFF_FFFF.
    ("SET LR0 CR2 ;;\nADD LR1 LR0 CR3 ;;", {0: 0x7FFF_FFF0, 1: 0x7FFF_FFEF}),
]


@pytest.mark.parametrize(("program", "expected"), _HAND_COMPUTED)
def test_lr_arithmetic_gives_hand_computed_values(program, expected):
    reads = [_read("lr", index) for index in expected]
    presets = [_write("cr", 14, 7), _write("cr", 5, 8)]
    outcomes = _same(program + "\nHALT ;;", *_CRS, *presets, _run(), *reads)
    assert [value for _, value in outcomes[-len(reads) :]] == list(expected.values())


# -- COND ----------------------------------------------------------------------

_BRANCHES = [
    "BEQ LR0 LR1 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "BEQ LR0 CR2 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "BNE LR0 CR2 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "BNE LR0 LR1 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    # Signed: CR3 is -1, CR4.H is negative.
    "BLT.S CR3 LR0 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "BLT.S CR2 CR3 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "BGE.S CR4.H CR5.L skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "BGE.S CR2 CR3 skip ;;\nINC LR2 1 ;;\nskip:\nINC LR3 1 ;;",
    "loop:\nINC LR0 1 ;;\nBLT.S LR0 CR6 loop ;;",
    # A branch reads the LRs at cycle start, before this word's INC.
    "loop:\nINC LR0 1 ; BNE LR0 CR6 loop ;;",
]


@pytest.mark.parametrize("program", _BRANCHES)
def test_branches_run_identically(program):
    (_, result), *_ = _same(program + "\nHALT ;;", *_CRS, _run())[len(_CRS) :]
    assert result.status.state is RunState.HALTED


def test_br_jumps_to_a_register_identically():
    program = "SET LR0 CR6 ;;\nBR LR1 ;;\n" + "NOP ;;\n" * 4 + "HALT ;;"
    _same(program, *_CRS, _write("lr", 6, 1), *_steps(4))


@pytest.mark.parametrize("target", ["CR3", "CR2", "CR4.H", "CR5.L"])
def test_a_branch_out_of_the_program_faults_f2_identically(target):
    outcomes = _same(f"BR {target} ;;\nHALT ;;", *_CRS, _run(), _step)
    assert outcomes[len(_CRS)][1].status.fault is FaultId.F2


# -- BREAK ---------------------------------------------------------------------


# LR1 is 4 at the start of word 1 and 5 at the start of word 2, so each
# BREAK.IFEQ matches at one of the words: a debugger would stop there.
@pytest.mark.parametrize("breaking", ["BREAK", "BREAK.IFEQ LR1 4", "BREAK.IFEQ LR1 5"])
def test_step_and_run_never_stop_at_a_break_identically(breaking):
    program = f"SET LR2 CR6 ;;\nINC LR1 1 ; {breaking} ;;\n{breaking} ;;\nHALT ;;"
    calls = [_write("lr", 4, 1), _step, _read("lr", 1), _step, _read("lr", 1), _run()]
    outcomes = _same(program, *_CRS, *calls)[len(_CRS) :]
    assert [outcomes[2], outcomes[4]] == [("returned", 4), ("returned", 5)]
    record = outcomes[3][1]
    assert record["outcome"] == "retired"
    assert [op["slot"] for op in record["slots"]] == ["lr"]  # BREAK is not issued
    result = outcomes[5][1]
    assert result.status.state is RunState.HALTED  # ran through word 2's break


# -- faults --------------------------------------------------------------------


@pytest.mark.parametrize(
    "word",
    [
        "SET LR0 CR2 ; SET LR0 CR3 ; INC LR3 1",
        "ADDBI LRD2 1 ; INC LR3 1",
        "ADDB LRD0 CR5 ; SET LR1 CR2",
        "INC LR5 1 ; DEC LR5 1 ; BEQ LR0 LR0 top",
    ],
)
def test_an_lr_conflict_faults_f3_precisely_identically(word):
    program = f"top:\nINC LR7 1 ;;\n{word} ;;\nHALT ;;"
    outcomes = _same(program, *_CRS, _step, _step, _step, lambda m: m.reset(m.element_format()))
    record = outcomes[len(_CRS) + 1][1]
    # Nothing of the word retired: no write, no op, the PC stays.
    assert (record["outcome"], record["fault"]) == ("fault", {"id": "F-3", "pc": 1})
    assert (record["slots"], record["reg_writes"], record["pc_after"]) == ([], [], 1)
    assert outcomes[len(_CRS) + 2][0] == "ConfigurationError"  # faulted: reset first


def _reserved_lr_word() -> int:
    """``INC LR0 1 ;;`` with LR sub-slot 0's opcode past the LR instructions (F-1)."""
    word = DecodedWord.from_word(assemble("INC LR1 1 ; INC LR0 1 ;;")[0])
    word[opcode_field(Slot.LR, 0)] = len(isa().instructions(Slot.LR))
    return word.to_word()


def test_a_disabled_f1_runs_the_word_with_the_slot_as_nop_identically():
    program = [_reserved_lr_word(), *assemble("HALT ;;")]
    disable = lambda model: model.set_fault_enable(FaultId.F1, False)  # noqa: E731
    outcomes = _same(program, disable, _step, _step)
    assert outcomes[1][1]["outcome"] == "retired"
    (_, record), *_ = _same(program, _step)  # enabled: F-1
    assert (record["outcome"], record["fault"]) == ("fault", {"id": "F-1", "pc": 0})


def test_a_disabled_f9_lets_the_run_go_on_identically():
    program = "loop:\nINC LR0 1 ;;\nBLT.S LR0 CR6 loop ;;\nHALT ;;"
    disable = lambda model: model.set_fault_enable(FaultId.F9, False)  # noqa: E731
    flags = lambda model: model.fault_flags()  # noqa: E731
    outcomes = _same(program, *_CRS, disable, _run(10), flags)
    assert outcomes[-2][1].status.state is RunState.HALTED
    assert FaultId.F9 in outcomes[-1][1]  # flagged, though disabled


@pytest.mark.parametrize("fault", list(FaultId))
@pytest.mark.parametrize("enabled", [False, True])
def test_fault_enables_are_set_or_refused_identically(fault, enabled):
    _same("HALT ;;", lambda model: model.set_fault_enable(fault, enabled), _run())


@pytest.mark.parametrize("enabled", [0, 1, "", "yes", None, 2.5])
@pytest.mark.parametrize("fault", [FaultId.F1, 1, FaultId.F7, 99, "F-1"])
def test_a_fault_enable_is_stored_as_given_identically(fault, enabled):
    reads = []
    for name in BACKENDS:
        model = ReferenceModel(backend=name)
        model.set_fault_enable(fault, enabled)
        read = [model.fault_enabled(f) for f in (FaultId.F1, FaultId.F7)]
        model.reset(model.element_format())
        reads.append((repr(read), [model.fault_enabled(f) for f in (FaultId.F1, FaultId.F7)]))
    assert reads[1] == reads[0]


@pytest.mark.parametrize("enabled", [False, True])
def test_an_unhashable_fault_is_refused_identically(enabled):
    errors = []
    for name in BACKENDS:
        with pytest.raises(TypeError) as error:
            ReferenceModel(backend=name).set_fault_enable([1], enabled)  # type: ignore[arg-type]
        errors.append(str(error.value))
    assert errors[1] == errors[0]


def test_fault_flags_stay_until_reset_identically():
    reset = lambda model: model.reset(model.element_format())  # noqa: E731
    load = lambda model: model.load_program(assemble("HALT ;;"))  # noqa: E731
    _same("INC LR0 1 ;;", _run(), load, _run(), reset, load, _run(-1), reset)


# -- the host's registers, PC and IMEM -------------------------------------------


@pytest.mark.parametrize("name", sorted(REGISTER_DEFINITIONS))
def test_every_register_is_written_and_read_identically(name):
    definition = REGISTER_DEFINITIONS[name]
    size = definition["size_bytes"]
    calls = []
    for index in range(definition["count"]):
        value: int | bytes = (
            bytes((index * 7 + i) & 0xFF for i in range(size))
            if definition["vector"]
            else 0x8000_0001 + index
        )
        calls.append(_write(name, value, index))
    calls.append(_write(name, 0 if not definition["vector"] else b"\x00" * size, -1))
    if definition["vector"]:
        bank = size * definition["count"]
        calls += [
            lambda m: m.write_register_bytes(name, 1, b"\xab\xcd"),
            lambda m: m.write_register_bytes(name, bank - 1, b"\x01\x02"),
            lambda m: m.write_register_bytes(name, -1, b"\x01"),
        ]
    else:
        calls.append(lambda m: m.write_register_bytes(name, 0, b"\x01"))
    _same(None, *calls)


@pytest.mark.parametrize(
    "call",
    [
        _write("cr", 5, 0),
        _write("cr", 5, 1),
        _write("cr", 1 << 32, 2),
        _write("cr", -1, 2),
        _write("cr", True, 2),
        _write("lr", 5, 16),
        _write("lr", b"\x00" * 4, 0),
        _write("r", b"\x00", 0),
        _write("r", 5, 0),
        _write("nope", 5, 0),
        lambda m: m.read_register("nope", 0),
        lambda m: m.read_register("cr", 16),
    ],
)
def test_a_bad_register_access_is_refused_identically(call):
    (outcome,) = _same("HALT ;;", call)
    assert outcome[0] == "ConfigurationError"


def test_host_writes_wait_for_a_halt_identically():
    _same("INC LR0 1 ;;\nHALT ;;", _step, _write("lr", 1, 0), _run(), _write("lr", 1, 0))


@pytest.mark.parametrize("pc", [0, 2, INST_MEM_WORDS, INST_MEM_WORDS + 1, -1, True])
def test_the_pc_is_written_identically(pc):
    program = "INC LR0 1 ;;\nINC LR1 1 ;;\nINC LR2 1 ;;\nHALT ;;"
    write = lambda model: model.write_pc(pc)  # noqa: E731
    _same(program, write, _run(), write, lambda m: m.load_program(assemble(program)), write)


def test_imem_is_read_identically():
    long = "INC LR0 1 ;;\n" * 4 + "HALT ;;"
    reads = [lambda m, pc=pc: m.read_imem(pc) for pc in (0, 3, 4, 5, INST_MEM_WORDS - 1)]
    bad = [lambda m, pc=pc: m.read_imem(pc) for pc in (INST_MEM_WORDS, -1)]
    shorter = lambda model: model.load_program(assemble("HALT ;;"))  # noqa: E731
    _same(None, *reads)
    _same(long, *reads, *bad, shorter, *reads)


def test_reset_keeps_the_program_identically():
    program = "SET LR0 CR2 ; INC LR1 1 ;;\nHALT ;;"
    reset = lambda model: model.reset(model.element_format())  # noqa: E731
    flip = lambda model: model.set_fault_enable(FaultId.F9, False)  # noqa: E731
    _same(program, *_CRS, flip, _run(), reset, _run(), lambda m: m.reset("nope"))
