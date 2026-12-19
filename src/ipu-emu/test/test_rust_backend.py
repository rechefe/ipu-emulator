"""The Rust backend against the Python one, through the reference-model API
only (planning/rust-port: the parity seam is ``ReferenceModel``).

Each parity test runs the same program, the same calls, on both backends and
requires identical commit records, ``Stats``, ``RunResult`` and ``status``,
and identical errors. The Python backend is the reference: no expected value here
comes from the Rust side.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import ConfigurationError, EmulatorFault
from ipu_emu.ipu import plans_for
from ipu_emu.reference import (
    NotYetPortedError,
    ReferenceModel,
    RunResult,
    RunState,
    Status,
    TraceWriter,
    read_trace,
)
from ipu_emu.rust_model import _native_instruction_facts
from ipu_emu.rust_records import native_errors
from ipu_isa.codec.word import DecodedWord, opcode_field, pack_program
from ipu_isa.errors import IpuError
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.slots import Slot
from ipu_isa.view import isa

BACKENDS = ("python", "rust")

NOP_HALT = "NOP ;;\nNOP ;;\nHALT ;;"


def _reserved_mult_word() -> int:
    """A NOP word whose MULT opcode is one no instruction has (F-1)."""
    word = DecodedWord.from_word(assemble("NOP ;;")[0])
    word[opcode_field(Slot.MULT)] = len(isa().instructions(Slot.MULT))
    return word.to_word()


def _models(program: list[int] | bytes | None) -> dict[str, ReferenceModel]:
    """A model per backend, with *program* loaded (``None``: none loaded)."""
    models = {name: ReferenceModel(backend=name) for name in BACKENDS}
    if program is not None:
        for model in models.values():
            model.load_program(program)
    return models


def _outcome(call: Callable[[], Any]) -> tuple[str, Any]:
    """What a call returned, or the type and message of what it raised."""
    try:
        return "returned", call()
    except (ConfigurationError, NotYetPortedError) as error:
        return type(error).__name__, str(error)


def _snapshot(model: ReferenceModel) -> tuple[Status, Any]:
    return model.status, model.stats()


def _same(program: list[int] | bytes | None, *calls: Callable[[ReferenceModel], Any]) -> list[Any]:
    """Make each call on both backends, in turn; require the same results,
    status and statistics after each. Returns the Python results."""
    models = _models(program)
    expected = []
    for call in calls:
        python, rust = (_outcome(lambda m=m, c=call: c(m)) for m in models.values())
        assert rust == python, call
        assert _snapshot(models["rust"]) == _snapshot(models["python"]), call
        expected.append(python)
    return expected


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _run(max_cycles: int | None = None) -> Callable[[ReferenceModel], Any]:
    return lambda model: model.run(max_cycles)


# -- parity --------------------------------------------------------------------


def test_a_nop_halt_program_steps_identically():
    results = _same(assemble(NOP_HALT), _step, _step, _step, _step)
    # The reference's own story, so a test that passes on both is about something.
    records = [value for kind, value in results[:3]]
    assert [(r.pc_before, r.pc_after, r.outcome) for r in records] == [
        (0, 1, "retired"),
        (1, 2, "retired"),
        (2, INST_MEM_WORDS, "halt"),
    ]
    assert results[3][0] == "ConfigurationError"  # a step after HALT


def test_a_nop_halt_program_runs_identically():
    (result,) = _same(assemble(NOP_HALT), _run())
    assert result == ("returned", RunResult(Status(RunState.HALTED, 2), 3))


def test_steps_then_a_run_add_up_identically():
    _same(assemble("NOP ;;\n" * 5 + "HALT ;;"), _step, _step, _run(), _run())


def test_a_program_file_loads_identically():
    _same(pack_program(assemble(NOP_HALT)), _step, _run())


def test_running_off_the_program_faults_f2_identically():
    results = _same(assemble("NOP ;;\nNOP ;;"), _run(), _step)
    assert results[0] == ("returned", RunResult(Status(RunState.FAULTED, 2, FaultId.F2), 2))


def test_stepping_off_the_program_faults_f2_identically():
    _same(assemble("NOP ;;"), _step, _step, _step, _run())


@pytest.mark.parametrize("limit", [0, 1, 2, 3, -1, 1 << 70])
def test_the_cycle_limit_faults_f9_identically(limit):
    _same(assemble(NOP_HALT), _run(limit))


def test_a_reserved_opcode_faults_f1_identically():
    results = _same([assemble("NOP ;;")[0], _reserved_mult_word()], _step, _step, _step)
    assert results[1][1].fault.id == FaultId.F1.label


def test_a_load_while_running_is_refused_identically():
    program = assemble(NOP_HALT)
    _same(program, _step, lambda model: model.load_program(program), _run())


def test_a_malformed_program_is_refused_identically():
    for program in ([1 << 300], b"\x00" * 3, [True], [0] * (INST_MEM_WORDS + 1)):
        python, rust = (
            _outcome(lambda b=b, p=program: ReferenceModel(backend=b).load_program(p))
            for b in BACKENDS
        )
        assert rust == python
        assert python[0] == "ConfigurationError"


def test_a_model_with_no_program_steps_identically():
    # IMEM holds no program: every word is idle, as in Python, until the
    # fetch past IMEM faults F-2.
    results = _same(None, _step, _step, _run(), _step)
    assert [(r.pc_before, r.pc_after, r.outcome, r.slots) for _, r in results[:2]] == [
        (0, 1, "retired", ()),
        (1, 2, "retired", ()),
    ]
    assert results[2] == (
        "returned",
        RunResult(Status(RunState.FAULTED, INST_MEM_WORDS, FaultId.F2), INST_MEM_WORDS - 2),
    )
    assert results[3][0] == "ConfigurationError"  # faulted: reset first


def test_a_model_with_no_program_runs_identically():
    (result,) = _same(None, _run())
    assert result == (
        "returned",
        RunResult(Status(RunState.FAULTED, INST_MEM_WORDS, FaultId.F2), INST_MEM_WORDS),
    )


@pytest.mark.parametrize("limit", [0, 5])
def test_a_model_with_no_program_honours_the_cycle_limit_identically(limit):
    _same(None, _run(limit))


def test_a_new_model_reports_identically():
    _same(None, lambda model: model.status, lambda model: model.stats())


def test_the_element_format_is_reported_identically():
    for fmt in ElementFormat:
        python, rust = (ReferenceModel(fmt, backend=b).element_format() for b in BACKENDS)
        assert rust == python == fmt


def test_a_run_traces_identically(tmp_path):
    traces = {}
    for name, model in _models(assemble("NOP ;;\n" * 3 + "HALT ;;")).items():
        model.step()
        path = tmp_path / f"{name}.jsonl"
        with TraceWriter(path, {"schema_version": "1.0.0"}) as trace:
            model.run(trace=trace)
        traces[name] = [r.to_json() for r in read_trace(path)[1]]
    assert traces["rust"] == traces["python"]
    assert [r["cycle"] for r in traces["python"]] == [0, 1, 2]


# -- not yet ported ------------------------------------------------------------


def test_a_program_with_an_unported_instruction_is_refused_by_name():
    model = ReferenceModel(backend="rust")
    before = model.status
    with pytest.raises(NotYetPortedError) as caught:
        model.load_program(
            assemble("NOP ;;\nACTIVATE.QUANTIZE relu CR15.L CR14.L CR3 LR1 ;;\nHALT ;;")
        )
    error = caught.value
    assert (error.slot, error.mnemonic, error.pc) == ("aaq", "ACTIVATE.QUANTIZE", 1)
    assert "aaq ACTIVATE.QUANTIZE" in str(error)
    assert model.status == before


#: The ReferenceModel members: the Rust backend runs every one (the parity tests).
PORTED = {
    "alias_profile",
    "arith_flags",
    "attach_alias_profile",
    "backend",
    "bind_tables",
    "debug_run",
    "element_format",
    "fault_enabled",
    "fault_flags",
    "load_program",
    "observe_xmem_accesses",
    "observe_xmem_reads",
    "observe_xmem_writes",
    "read_imem",
    "read_register",
    "read_xmem",
    "read_xmem_metadata",
    "reset",
    "run",
    "set_fault_enable",
    "stats",
    "status",
    "step",
    "table_row",
    "tables",
    "trace_header",
    "write_pc",
    "write_register",
    "write_register_bytes",
    "write_xmem",
    "write_xmem_metadata",
}


def test_every_method_is_ported():
    public = {name for name in vars(ReferenceModel) if not name.startswith("_")}
    assert public == PORTED


def test_only_the_extensions_errors_are_translated():
    with pytest.raises(NotYetPortedError):
        with native_errors():
            raise NotImplementedError("lr", "SET", 3)  # the extension's shape
    with pytest.raises(NotImplementedError) as caught:
        with native_errors():
            raise NotImplementedError("something else")
    assert not isinstance(caught.value, NotYetPortedError)


def test_not_yet_ported_is_neither_a_fault_nor_a_configuration_error():
    assert issubclass(NotYetPortedError, NotImplementedError)
    assert issubclass(NotYetPortedError, IpuError)  # like every emulator error
    assert not issubclass(NotYetPortedError, (EmulatorFault, ConfigurationError))


# -- selecting the backend -----------------------------------------------------


@pytest.mark.parametrize("name", ["python", "rust", "RUST"])
def test_the_constructor_selects_the_backend(name, monkeypatch):
    monkeypatch.setenv("IPU_EMU_BACKEND", "python" if name.lower() == "rust" else "rust")
    assert ReferenceModel(backend=name).backend == name.lower()


@pytest.mark.parametrize("name", ["python", "rust"])
def test_the_environment_selects_the_backend(name, monkeypatch):
    monkeypatch.setenv("IPU_EMU_BACKEND", name)
    assert ReferenceModel().backend == name


def test_the_build_selects_the_backend(monkeypatch):
    # BUILD.bazel passes the backend --config=rust selects, or python.
    monkeypatch.delenv("IPU_EMU_BACKEND", raising=False)
    assert ReferenceModel().backend == os.environ["EXPECTED_BUILD_BACKEND"]


@pytest.mark.parametrize("source", ["constructor", "environment"])
def test_an_unknown_backend_is_a_configuration_error(source, monkeypatch):
    monkeypatch.setenv("IPU_EMU_BACKEND", "cobol" if source == "environment" else "python")
    with pytest.raises(ConfigurationError, match="unknown backend 'cobol'"):
        ReferenceModel(backend="cobol" if source == "constructor" else None)


def _python_plans() -> dict[tuple[str, str], Any]:
    return {
        (slot.value, plan.inst_name): plan
        for slot in Slot
        for _, plans in plans_for(slot)
        for plan in plans
    }


def test_every_ported_instruction_with_a_python_predicate_has_a_rust_one():
    """A ported instruction whose Python plan has a fault predicate
    (``check_<name>``) has its Rust one in the generated check dispatch, and
    no other has: a forgotten predicate would skip the fault."""
    python = _python_plans()
    facts = _native_instruction_facts()
    assert {(slot, mnemonic) for slot, mnemonic, *_ in facts} == set(python)
    ported = [(slot, mnemonic, check) for slot, mnemonic, run, check, _ in facts if run]
    assert any(slot == "load" for slot, _, _ in ported)
    for slot, mnemonic, has_check in ported:
        assert has_check == (python[slot, mnemonic].check is not None), (slot, mnemonic)


def test_every_instructions_xmem_statistic_is_pythons():
    """Rust's hand-written map of the XMEM statistic an op bumps (its access
    kind for the observers) is Python's, for every instruction."""
    python = _python_plans()
    kinds = {"xmem_reads": False, "xmem_writes": True}
    for slot, mnemonic, _, _, write in _native_instruction_facts():
        assert write == kinds.get(python[slot, mnemonic].stat), (slot, mnemonic)
