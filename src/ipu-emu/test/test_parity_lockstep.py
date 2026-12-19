"""LockstepModel (#352): a ReferenceModel on both backends at once, compared
at every call.

The Python backend is the reference. Each injected difference is a stand-in
"Rust" model: the Python backend with one thing changed, so the comparison
itself is what is under test. The real backends run in the other tests.
"""

from __future__ import annotations

import dataclasses
import inspect
import struct
from typing import Any

import pytest
from parity_lockstep import LockstepModel, ParityMismatch

from ipu_as.lark_tree import assemble
from ipu_emu.reference import (
    AliasProfile,
    ConfigurationError,
    EmulatorError,
    ReferenceModel,
    RunResult,
    TraceWriter,
    read_trace,
)
from ipu_isa.cr_halves import qf
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.nx8 import Nx8Format

LOOP = "SET LR2 CR6 ;;\nloop:\nINC LR0 1 ;;\nBLT.S LR0 LR2 loop ; BREAK ;;\nHALT ;;"
#: Writes XMEM row 30 and its metadata word (an AaQ store).
STORE = "ACTIVATE.QUANTIZE identity CR15.L CR14.L CR2 LR0 ;;\nHALT ;;"


def _store(model: ReferenceModel) -> ReferenceModel:
    model.load_program(assemble(STORE))
    model.write_register("cr", 30, 2)
    model.write_register("cr", qf(Nx8Format(sign=1, exp_format=4, num_bits=8)), 14)
    model.write_register("r_acc", struct.pack("<128f", *([2.0] * 128)))
    return model


def _loop(model: ReferenceModel) -> ReferenceModel:
    model.load_program(assemble(LOOP))
    model.write_register("cr", 5, 6)
    return model


def _stand_in(cls: type[ReferenceModel]) -> Any:
    return lambda fmt: cls(fmt, backend="python")


class _Shifted(ReferenceModel):
    """Traces each record with ``pc_after`` off by one from the second on."""

    def run(self, max_cycles: int | None = None, *, trace: Any = None) -> RunResult:
        class Writer:
            count = 0

            def write(self, record: Any) -> None:
                shift = int(Writer.count > 0)
                Writer.count += 1
                trace.write(dataclasses.replace(record, pc_after=record.pc_after + shift))

        return super().run(max_cycles, trace=Writer())


class _ShortTrace(ReferenceModel):
    """Leaves the last record out of its trace."""

    def run(self, max_cycles: int | None = None, *, trace: Any = None) -> RunResult:
        records: list[Any] = []

        class Writer:
            def write(self, record: Any) -> None:
                records.append(record)

        result = super().run(max_cycles, trace=Writer())
        for record in records[:-1]:
            trace.write(record)
        return result


class _LrOff(ReferenceModel):
    """Reads LR0 one higher than it is."""

    def read_register(self, name: str, index: int = 0) -> int | bytes:
        value = super().read_register(name, index)
        return value + 1 if (name, index) == ("lr", 0) and isinstance(value, int) else value


class _NoXmemWrite(ReferenceModel):
    """Drops the program's XMEM writes from its records' step."""

    def step(self) -> Any:
        record = super().step()
        return dataclasses.replace(record, xmem_writes=())


class _WideWrites(ReferenceModel):
    """Reports each XMEM write one byte wider than it is."""

    def observe_xmem_writes(self, callback: Any) -> Any:
        return super().observe_xmem_writes(lambda address, size: callback(address, size + 1))


class _NoProfile(ReferenceModel):
    """Attaches a profile of its own in place of the one it is given."""

    def attach_alias_profile(self, profile: AliasProfile) -> None:
        super().attach_alias_profile(AliasProfile(metadata=profile.metadata))


class _RefusesPc(ReferenceModel):
    """Refuses every PC write."""

    def write_pc(self, pc: int) -> None:
        raise ConfigurationError("no PC writes here")


class _OtherMessage(ReferenceModel):
    """Raises its own message where the Python backend raises."""

    def write_pc(self, pc: int) -> None:
        try:
            super().write_pc(pc)
        except ConfigurationError:
            raise ConfigurationError("another message") from None


class _QuitRun(ReferenceModel):
    """Ends each run with ``quit`` set."""

    def run(self, max_cycles: int | None = None, *, trace: Any = None) -> RunResult:
        return dataclasses.replace(super().run(max_cycles, trace=trace), quit=True)


class _IntFlag(ReferenceModel):
    """Answers ``fault_enabled`` with an ``int``, not a ``bool``."""

    def fault_enabled(self, fault: FaultId) -> Any:
        return int(super().fault_enabled(fault))


def _bad_store(model: ReferenceModel) -> ReferenceModel:
    """STORE with CR14 left at 0, no valid QF half: both backends raise."""
    model.load_program(assemble(STORE))
    return model


def test_every_public_method_of_the_api_is_compared():
    public = {
        name
        for name, member in inspect.getmembers(ReferenceModel)
        if not name.startswith("_") and (callable(member) or isinstance(member, property))
    }
    mine = {name for name in public if name in LockstepModel.__dict__}
    assert mine == public


@pytest.mark.parametrize("program", [_loop, _store])
def test_both_backends_run_a_program_alike(program, tmp_path):
    model = program(LockstepModel())
    with TraceWriter(tmp_path / "t.jsonl", model.trace_header()) as trace:
        result = model.run(100, trace=trace)
    reference = program(ReferenceModel(backend="python"))
    assert result == reference.run(100)
    assert model.stats() == reference.stats()
    _, records = read_trace(tmp_path / "t.jsonl")
    assert len(records) == result.cycles


def test_a_step_compares_the_records():
    model = _store(LockstepModel())
    record = model.step()
    assert [w.address for w in record.xmem_writes] == [30 * 128]


def test_an_error_both_raise_is_raised_again():
    model = LockstepModel()
    with pytest.raises(ConfigurationError):
        model.write_pc(1 << 20)


def test_the_observers_report_to_the_caller_and_are_compared():
    model = _store(LockstepModel())
    writes: list[tuple[int, int]] = []
    model.observe_xmem_writes(lambda address, size: writes.append((address, size)))
    model.run(100)
    assert writes == [(30 * 128, 128)]


def test_a_record_difference_names_the_cycle_pc_and_field():
    model = _loop(LockstepModel(rust=_stand_in(_Shifted)))
    with pytest.raises(ParityMismatch, match=r"^run: cycle 1, PC 1 .*record field pc_after"):
        model.run(100)


def test_a_trace_with_fewer_records_differs():
    model = _loop(LockstepModel(rust=_stand_in(_ShortTrace)))
    with pytest.raises(ParityMismatch, match="rust wrote no more"):
        model.run(100)


def test_the_state_after_a_run_is_compared():
    model = _loop(LockstepModel(rust=_stand_in(_LrOff)))
    with pytest.raises(ParityMismatch, match=r"after a run of \d+ words: read_register\('lr', 0\)"):
        model.run(100)


def test_a_step_record_difference_is_found():
    model = _store(LockstepModel(rust=_stand_in(_NoXmemWrite)))
    with pytest.raises(ParityMismatch, match="record field xmem_writes"):
        model.step()


def test_a_host_read_difference_is_found():
    model = LockstepModel(rust=_stand_in(_LrOff))
    with pytest.raises(ParityMismatch, match=r"read_register\('lr', 0\): python returned 0"):
        model.read_register("lr", 0)


def test_both_formats_are_compared():
    model = _loop(LockstepModel(ElementFormat.FP32))
    assert model.element_format() is ElementFormat.FP32
    assert model.run(100).status.state.name == "HALTED"


def test_debug_run_is_not_compared():
    with pytest.raises(EmulatorError, match="not debug_run"):
        LockstepModel().debug_run(lambda model, cycles: None)


def test_an_observer_report_difference_is_found():
    model = _store(LockstepModel(rust=_stand_in(_WideWrites)))
    model.observe_xmem_writes(lambda address, size: None)
    with pytest.raises(
        ParityMismatch, match=r"observe_xmem_writes: report 0: python \(3840, 128\)"
    ):
        model.run(100)


def test_an_alias_profile_difference_is_found():
    model = _loop(LockstepModel(rust=_stand_in(_NoProfile)))
    model.attach_alias_profile(AliasProfile(metadata={"kernel": "test"}))
    with pytest.raises(ParityMismatch, match="after a run of .*: alias profile: python"):
        model.run(100)


def test_rust_raising_where_python_returns_differs():
    model = LockstepModel(rust=_stand_in(_RefusesPc))
    with pytest.raises(ParityMismatch, match=r"write_pc\(1\): python returned None, rust"):
        model.write_pc(1)


def test_both_raising_with_different_messages_differs():
    model = LockstepModel(rust=_stand_in(_OtherMessage))
    with pytest.raises(ParityMismatch, match="another message"):
        model.write_pc(1 << 20)


def test_a_run_result_difference_is_found():
    model = _loop(LockstepModel(rust=_stand_in(_QuitRun)))
    with pytest.raises(ParityMismatch, match="^run: python returned .*quit=False"):
        model.run(100)


def test_values_of_another_type_differ():
    model = LockstepModel(rust=_stand_in(_IntFlag))
    with pytest.raises(ParityMismatch, match=r"fault_enabled\(.*\): python returned"):
        model.fault_enabled(next(iter(FaultId)))


def test_both_raising_alike_still_compares_the_state_after_a_run():
    model = _bad_store(LockstepModel(rust=_stand_in(_LrOff)))
    with pytest.raises(ParityMismatch, match=r"after run\(\) raised CrContentError: read_register"):
        model.run(100)


def test_both_raising_alike_still_compares_the_state_after_a_step():
    model = _bad_store(LockstepModel(rust=_stand_in(_LrOff)))
    with pytest.raises(
        ParityMismatch, match=r"after step\(\) raised CrContentError: read_register"
    ):
        model.step()


def test_an_error_both_raise_alike_with_the_same_state_is_raised_again():
    model = _bad_store(LockstepModel())
    with pytest.raises(EmulatorError, match="QF half"):
        model.run(100)
