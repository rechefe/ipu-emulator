"""The Rust backend against the Python one, through the reference-model API
only (planning/rust-port: the parity seam is ``ReferenceModel``).

Each parity test runs the same program, the same calls, on both backends and
requires identical commit records, ``Stats``, ``RunResult`` and ``status``,
and identical errors. The Python backend is the oracle: no expected value here
comes from the Rust side.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pytest

from ipu_as.lark_tree import assemble
from ipu_emu.errors import ConfigurationError, EmulatorFault
from ipu_emu.reference import (
    AliasProfile,
    DebugAction,
    NotYetPortedError,
    ReferenceModel,
    RunResult,
    RunState,
    Status,
    TraceWriter,
    read_trace,
)
from ipu_emu.rust_model import _native_errors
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
    oracle = []
    for call in calls:
        python, rust = (_outcome(lambda m=m, c=call: c(m)) for m in models.values())
        assert rust == python, call
        assert _snapshot(models["rust"]) == _snapshot(models["python"]), call
        oracle.append(python)
    return oracle


def _step(model: ReferenceModel) -> Any:
    return model.step()


def _run(max_cycles: int | None = None) -> Callable[[ReferenceModel], Any]:
    return lambda model: model.run(max_cycles)


# -- parity --------------------------------------------------------------------


def test_a_nop_halt_program_steps_identically():
    results = _same(assemble(NOP_HALT), _step, _step, _step, _step)
    # The oracle's own story, so a test that passes on both is about something.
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
        model.load_program(assemble("NOP ;;\nSET LR0 CR2 ;;\nHALT ;;"))
    error = caught.value
    assert (error.slot, error.mnemonic, error.pc) == ("lr", "SET", 1)
    assert "lr SET" in str(error)
    assert model.status == before


def test_an_unported_method_is_refused_by_name():
    model = ReferenceModel(backend="rust")
    with pytest.raises(NotYetPortedError, match=r"ReferenceModel\.read_register"):
        model.read_register("lr", 0)


#: A call of every ReferenceModel method the Rust backend has not ported.
UNPORTED: dict[str, Callable[[ReferenceModel], Any]] = {
    "reset": lambda m: m.reset(ElementFormat.NX8),
    "set_fault_enable": lambda m: m.set_fault_enable(FaultId.F9, False),
    "read_imem": lambda m: m.read_imem(0),
    "read_register": lambda m: m.read_register("lr", 0),
    "write_register": lambda m: m.write_register("lr", 1, 0),
    "write_register_bytes": lambda m: m.write_register_bytes("r", 0, b"\x01"),
    "write_pc": lambda m: m.write_pc(1),
    "read_xmem": lambda m: m.read_xmem(0, 1),
    "write_xmem": lambda m: m.write_xmem(0, b"\x01"),
    "read_xmem_metadata": lambda m: m.read_xmem_metadata(0),
    "write_xmem_metadata": lambda m: m.write_xmem_metadata(0, 1),
    "observe_xmem_reads": lambda m: m.observe_xmem_reads(lambda a, s: None),
    "observe_xmem_writes": lambda m: m.observe_xmem_writes(lambda a, s: None),
    "observe_xmem_accesses": lambda m: m.observe_xmem_accesses(lambda access: None),
    "bind_tables": lambda m: m.bind_tables({0: (0, 1)}),
    "tables": lambda m: m.tables(),
    "table_row": lambda m: m.table_row(0, 0),
    "debug_run": lambda m: m.debug_run(lambda model, cycles: DebugAction.CONTINUE),
    "attach_alias_profile": lambda m: m.attach_alias_profile(AliasProfile()),
    "alias_profile": lambda m: m.alias_profile(),
    "fault_enabled": lambda m: m.fault_enabled(FaultId.F9),
    "fault_flags": lambda m: m.fault_flags(),
    "arith_flags": lambda m: m.arith_flags(),
    "trace_header": lambda m: m.trace_header(),
}

#: The ReferenceModel members the Rust backend runs (the parity tests above).
PORTED = {"backend", "element_format", "load_program", "run", "stats", "status", "step"}


def test_every_method_is_ported_or_listed_as_not_yet_ported():
    public = {name for name in vars(ReferenceModel) if not name.startswith("_")}
    assert public == PORTED | set(UNPORTED)


@pytest.mark.parametrize("method", sorted(UNPORTED))
def test_each_unported_method_raises_and_changes_nothing(method):
    model = ReferenceModel(backend="rust")
    model.load_program(assemble(NOP_HALT))
    model.step()
    before = _snapshot(model)
    with pytest.raises(NotYetPortedError, match=rf"ReferenceModel\.{method}\b") as caught:
        UNPORTED[method](model)
    assert (caught.value.slot, caught.value.mnemonic, caught.value.pc) == (None, None, None)
    assert _snapshot(model) == before
    # The Python backend runs the same call.
    UNPORTED[method](_models(assemble(NOP_HALT))["python"])


def test_only_the_extensions_errors_are_translated():
    with pytest.raises(NotYetPortedError):
        with _native_errors():
            raise NotImplementedError("lr", "SET", 3)  # the extension's shape
    with pytest.raises(NotImplementedError) as caught:
        with _native_errors():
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
