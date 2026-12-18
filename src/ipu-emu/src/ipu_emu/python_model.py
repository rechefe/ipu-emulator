"""The Python backend of :class:`~ipu_emu.reference.ReferenceModel`: this
package's emulator, the oracle every other backend is checked against
(planning/rust-port, D1).

:class:`PythonModel` does what each ``ReferenceModel`` method's docstring
says; the docstrings live there, once. Not part of the API: a tool reaches it
through ``ReferenceModel`` only.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from ipu_emu.alias_profile import AliasProfile
from ipu_emu.commit import CommitCollector, CommitRecord
from ipu_emu.emulator import DebugAction, load_program, run_with_debug
from ipu_emu.errors import ConfigurationError, EmulatorFault
from ipu_emu.geometry import table_row, table_row_check
from ipu_emu.host_access import (
    check_pc,
    check_steppable,
    checked_table_set,
    register,
    run_status,
    vector_bank_bytes,
)
from ipu_emu.ipu import Ipu
from ipu_emu.ipu_state import IpuState
from ipu_emu.program_file import program_words
from ipu_emu.run_clock import RunClock
from ipu_emu.run_control import RunControl
from ipu_emu.run_status import RunResult, RunState, Stats, Status
from ipu_emu.trace import TraceWriter, trace_header
from ipu_emu.xmem_access import XmemAccess, XmemAccessObserver
from ipu_isa.codec.word import DecodedWord
from ipu_isa.constants import CR_READ_ONLY_INITIAL_VALUES
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.formats import ElementFormat

__all__ = ["PythonModel"]


class PythonModel:
    """One IPU, emulated in Python.

    Args:
        fmt: The element format to start in.
    """

    def __init__(self, fmt: ElementFormat) -> None:
        self._state = IpuState(fmt=fmt)
        self._ipu = Ipu(self._state)
        self._collector = CommitCollector(self._state)
        self._started = False
        # True while debug_run's callback runs: the model is stopped between
        # words and the host may write registers, XMEM and the PC.
        self._at_stop = False

    # -- setup ---------------------------------------------------------------

    def reset(self, fmt: ElementFormat) -> None:
        """See ``ReferenceModel.reset``."""
        self._not_at_stop()
        self._state.reset(fmt)
        self._ipu.cycle.reset()
        self._new_collector()
        self._started = False

    def load_program(self, words: bytes | Sequence[int]) -> None:
        """See ``ReferenceModel.load_program``."""
        self._writable()
        decoded: list[dict[str, int]] = [
            DecodedWord.from_word(word) for word in program_words(words)
        ]
        load_program(self._state, decoded)
        self._state.program_counter = 0
        self._state.halt = None
        self._state.quit_requested = False
        self._state.stats.reset()
        self._new_collector()
        self._started = False

    def set_fault_enable(self, fault: FaultId, enabled: bool) -> None:
        """See ``ReferenceModel.set_fault_enable``."""
        self._not_at_stop()
        self._state.faults.set_enabled(fault, enabled)

    def element_format(self) -> ElementFormat:
        """See ``ReferenceModel.element_format``."""
        fmt: ElementFormat = self._state.fmt
        return fmt

    def read_imem(self, pc: int) -> int | None:
        """See ``ReferenceModel.read_imem``."""
        word = self._state.inst_mem[check_pc(pc, past_imem=False, what="IMEM has words")]
        return None if word is None else DecodedWord(word).to_word()

    # -- registers and XMEM --------------------------------------------------

    def read_register(self, name: str, index: int) -> int | bytes:
        """See ``ReferenceModel.read_register``."""
        definition, size = register(name, index)
        data = bytes(self._state.regfile.view(name)[index * size : (index + 1) * size])
        return data if definition["vector"] else int.from_bytes(data, "little")

    def write_register(self, name: str, value: int | bytes, index: int) -> None:
        """See ``ReferenceModel.write_register``."""
        self._host_writable()
        definition, size = register(name, index)
        if name == "cr" and index in CR_READ_ONLY_INITIAL_VALUES:
            raise ConfigurationError(f"CR{index} is read-only to the host")
        if definition["vector"]:
            if not isinstance(value, (bytes, bytearray)) or len(value) != size:
                raise ConfigurationError(f"{name}[{index}] takes {size} bytes")
            data = bytes(value)
        else:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < 1 << (8 * size)
            ):
                raise ConfigurationError(f"{name}[{index}] takes an unsigned {8 * size}-bit int")
            data = value.to_bytes(size, "little")
        self._state.regfile.mutable(name, index * size, size)[:] = data

    def write_register_bytes(self, name: str, offset: int, data: bytes) -> None:
        """See ``ReferenceModel.write_register_bytes``."""
        self._host_writable()
        size = vector_bank_bytes(name)
        if offset < 0 or offset + len(data) > size:
            raise ConfigurationError(
                f"{name}[{offset}:{offset + len(data)}] is outside the bank's {size} bytes"
            )
        self._state.regfile.mutable(name, offset, len(data))[:] = bytes(data)

    def write_pc(self, pc: int) -> None:
        """See ``ReferenceModel.write_pc``."""
        self._host_writable()
        if not self._at_stop and self._started and self.status.state is RunState.HALTED:
            raise ConfigurationError(
                "the PC of a model that halted after running is not written: "
                "reset or load a program first"
            )
        self._state.program_counter = check_pc(pc, past_imem=True, what="a PC is")

    def read_xmem(self, address: int, size: int) -> bytes:
        """See ``ReferenceModel.read_xmem``."""
        return self._state.xmem.snapshot_bytes(address, size)

    def write_xmem(self, address: int, data: bytes) -> None:
        """See ``ReferenceModel.write_xmem``."""
        self._host_writable()
        self._state.xmem.write_address(address, bytes(data))

    def read_xmem_metadata(self, address: int) -> int:
        """See ``ReferenceModel.read_xmem_metadata``."""
        return self._state.xmem.snapshot_metadata(address)

    def write_xmem_metadata(self, address: int, word: int) -> None:
        """See ``ReferenceModel.write_xmem_metadata``."""
        self._host_writable()
        self._state.xmem.write_metadata(address, word)

    # -- running -------------------------------------------------------------

    def observe_xmem_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_reads``."""

        def observe(kind: str, address: int, size: int, data: object) -> None:
            if kind == "read" and size:
                callback(address, size)

        detach: Callable[[], None] = self._state.xmem.add_observer(observe)
        return detach

    def observe_xmem_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_writes``."""

        def observe(kind: str, address: int, size: int, data: object) -> None:
            if kind == "write":
                callback(address, size)

        detach: Callable[[], None] = self._state.xmem.add_observer(observe)
        return detach

    def observe_xmem_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_accesses``."""
        detach: Callable[[], None] = self._state.add_cycle_observer(
            XmemAccessObserver(callback, self._state)
        )
        return detach

    def bind_tables(self, tables: Mapping[int, tuple[int, int]] | None) -> None:
        """See ``ReferenceModel.bind_tables``."""
        self._writable()
        if tables is None:
            self._state.table_map = None
            return
        self._state.table_map = checked_table_set(self._state, tables)

    def tables(self) -> Mapping[int, tuple[int, int]] | None:
        """See ``ReferenceModel.tables``."""
        tables = self._state.table_map
        return None if tables is None else dict(tables)

    def table_row(self, table_id: int, offset: int) -> int:
        """See ``ReferenceModel.table_row``."""
        fault = table_row_check(self._state, table_id, offset)
        if fault is not None:
            raise ConfigurationError(fault[1])
        row: int = table_row(self._state, table_id, offset)
        return row

    def step(self) -> CommitRecord:
        """See ``ReferenceModel.step``."""
        self._steppable()
        clock = RunClock(self._state)
        clock.begin_run(reset_stats=not self._started)
        try:
            self._ipu.cycle.step(honour_break=False)
            clock.count_cycle()
        except EmulatorFault:
            pass  # the fault is in the word's record and in ``status``
        finally:
            clock.end_run()
        self._started = True
        (record,) = self._collector.take()
        return record

    def run(self, max_cycles: int | None, trace: TraceWriter | None) -> RunResult:
        """See ``ReferenceModel.run``."""
        self._steppable()
        clock = RunClock(self._state, max_cycles)
        clock.begin_run(reset_stats=not self._started)
        numbering = itertools.count()  # the trace's record numbers
        try:
            while self._state.halt is None:
                clock.admit()
                self._ipu.cycle.step(honour_break=False)
                clock.count_cycle()
                self._flush(trace, numbering)
        except EmulatorFault:
            pass  # the fault is in the last record and in ``status``
        finally:
            clock.end_run()
            self._flush(trace, numbering)
        self._started = True
        return RunResult(self.status, clock.cycles)

    def debug_run(
        self,
        callback: Callable[[int], DebugAction],
        break_on_entry: bool,
        max_cycles: int | None,
        control: RunControl | None,
    ) -> RunResult:
        """See ``ReferenceModel.debug_run``; *callback* takes the words
        retired so far (the facade passes the model itself)."""
        self._steppable()
        before = self._state.stats.total_cycles if self._started else 0
        quit = False

        def stop(state: object, cycles: int) -> DebugAction:
            self._at_stop = True
            try:
                return callback(cycles)
            finally:
                self._at_stop = False

        try:
            cycles = run_with_debug(
                self._state,
                stop,
                max_cycles,
                control=control,
                break_on_entry=break_on_entry,
                reset_stats=not self._started,
            )
            quit = self._state.quit_requested
        except EmulatorFault:
            # The fault is in ``status``; the run's words are in the statistics.
            cycles = self._state.stats.total_cycles - before
        except KeyboardInterrupt:
            # Ctrl-C ends the run as a quit. At a stop (the callback waiting
            # for input) the model is between words; elsewhere the word in
            # flight may be partly done.
            self._state.quit_requested = quit = True
            cycles = self._state.stats.total_cycles - before
        finally:
            self._started = True
            self._collector.take()  # a debug run writes no trace
            self._collector.drop_stop()  # a stop it quit at is not the next word's
        return RunResult(self.status, cycles, quit)

    def attach_alias_profile(self, profile: AliasProfile) -> None:
        """See ``ReferenceModel.attach_alias_profile``."""
        self._writable()
        if not isinstance(profile, AliasProfile):
            raise ConfigurationError(f"{profile!r} is no AliasProfile")
        if profile.filled:
            raise ConfigurationError("a filled AliasProfile is a result: attach a new one")
        bridge = profile.observer
        if bridge is not None and bridge.state is not None and bridge.state is not self._state:
            raise ConfigurationError("an AliasProfile belongs to a single model")
        if bridge is not None and bridge.state is None:
            profile.detach()  # its model is gone (collected): the profile is free again
        old = self._state.alias_profile
        if old is not None and old is not profile:
            old.detach()  # the replaced profile stops watching this model
        self._state.alias_profile = profile
        self._state.stats.alias_profile = profile
        self._ipu = Ipu(self._state)  # the engine binds the profile's observer when built

    def alias_profile(self) -> AliasProfile | None:
        """See ``ReferenceModel.alias_profile``."""
        profile: AliasProfile | None = self._state.alias_profile
        return profile

    def stats(self) -> Stats:
        """See ``ReferenceModel.stats``."""
        stats = self._state.stats
        return Stats(
            cycles=stats.total_cycles,
            mult_active_cycles=stats.mult_active_cycles,
            acc_active_cycles=stats.acc_active_cycles,
            xmem_reads=stats.xmem_reads,
            xmem_writes=stats.xmem_writes,
            mult_lane_ops=stats.mult_lane_ops,
            mult_identity_lane_ops=stats.mult_identity_lane_ops,
            lane_occupancy=stats.lane_occupancy,
            effective_mac_utilization=stats.effective_mac_utilization,
        )

    def fault_enabled(self, fault: FaultId) -> bool:
        """See ``ReferenceModel.fault_enabled``."""
        if not isinstance(fault, FaultId):
            raise ConfigurationError(f"{fault!r} is no FaultId")
        return self._state.faults.enable[fault]

    def fault_flags(self) -> frozenset[FaultId]:
        """See ``ReferenceModel.fault_flags``."""
        return frozenset(self._state.faults.sticky)

    def arith_flags(self) -> frozenset[ArithmeticEvent]:
        """See ``ReferenceModel.arith_flags``."""
        return frozenset(self._state.arith_flags)

    def trace_header(self) -> dict[str, Any]:
        """See ``ReferenceModel.trace_header``."""
        return trace_header(self._state)

    @property
    def status(self) -> Status:
        """See ``ReferenceModel.status``."""
        return run_status(self._state, self._started)

    # -- helpers -------------------------------------------------------------

    def _new_collector(self) -> None:
        self._collector.close()
        self._collector = CommitCollector(self._state)

    def _flush(self, trace: TraceWriter | None, numbering: Iterator[int]) -> None:
        records = self._collector.take()
        if trace is not None:
            for record in records:
                trace.write(dataclasses.replace(record, cycle=next(numbering)))

    def _not_at_stop(self) -> None:
        if self._at_stop:
            raise ConfigurationError("refused at a debug_run stop: return from the callback first")

    def _writable(self) -> None:
        self._not_at_stop()
        self._host_writable()

    def _host_writable(self) -> None:
        """Halted, or stopped in ``debug_run``: the host may write registers,
        XMEM and the PC."""
        if self._at_stop:
            return
        state = self.status.state
        if state is not RunState.HALTED:
            raise ConfigurationError(
                f"the host writes only while the model is halted; it is {state.value}"
            )

    def _steppable(self) -> None:
        self._not_at_stop()
        check_steppable(self._state, self.status)
