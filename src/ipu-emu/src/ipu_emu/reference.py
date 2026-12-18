"""The stable reference-model API, v2 (E04-30, D5, Q10, Q11, ADR 0007).

A small, fixed interface for RTL verification: a testbench resets the model,
loads a program, sets registers and XMEM while the model is halted, steps it
cycle by cycle and compares each :class:`~ipu_emu.commit.CommitRecord` with
the RTL. Only the names in ``__all__`` and the records :meth:`step` returns
are the contract; everything else in ``ipu_emu`` may change. :data:`API_VERSION`
follows Q11: a change to a public name, signature or record field bumps it (a
breaking one, its major number), and ``test_reference_api_contract.py`` holds
the snapshot.

Register names are ``ipu_isa``'s (``ipu_isa.registers.REGISTER_DEFINITIONS``),
and ``index`` picks the register within its bank (``lr``: LR0-LR15, ``cr``:
CR0-CR15, ``r``: R0-R1). ``lr`` and ``cr`` read and write as unsigned 32-bit
ints, the others as bytes. ``r_wide_debug`` and ``r_cyclic_wide_debug`` are
emulator-only: they hold the operands of the FP32 mode, which the hardware
does not have. ``r_meta``, ``r_cyclic_meta`` and ``aaq_lut`` hold
row metadata and the AaQ LUT (ADR 0007), as bytes. No method returns an emulator object.

A host access the IPU refuses with an AXI error (faults.md, "Illegal host
accesses", IPU-FLT-7) raises :class:`~ipu_emu.errors.ConfigurationError`:
the host acts between cycles, never inside one.

Until the steppable engine lands, run control is the emulator's own
(``RunClock``, ``Cycle``); the engine will take it over behind this API.

Names in ``__all__`` defined in other ``ipu_emu`` modules are re-exported: a tool
imports them from here, never from the module that defines them (2.3.0).
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Final, TypeAlias

# Re-exports keep their names: the signatures the contract snapshot pins use them.
from ipu_emu.alias_profile import AliasProfile
from ipu_emu.commit import CommitCollector as _CommitCollector
from ipu_emu.commit import CommitRecord
from ipu_emu.emulator import DebugAction
from ipu_emu.emulator import load_program as _load_program
from ipu_emu.emulator import run_with_debug as _run_with_debug
from ipu_emu.errors import ConfigurationError, EmulatorFault
from ipu_emu.geometry import EIGHT_BIT_ROWS as _EIGHT_BIT_ROWS
from ipu_emu.geometry import is_wide_format as _is_wide_format
from ipu_emu.geometry import table_row as _table_row
from ipu_emu.geometry import table_row_check as _table_row_check
from ipu_emu.host_access import check_pc as _check_pc
from ipu_emu.host_access import check_steppable as _check_steppable
from ipu_emu.host_access import checked_table_set as _checked_table_set
from ipu_emu.host_access import register as _register
from ipu_emu.host_access import run_status as _run_status
from ipu_emu.host_access import vector_bank_bytes as _vector_bank_bytes
from ipu_emu.ipu import XMEM_ADDRESSABLE_ROWS as _XMEM_ADDRESSABLE_ROWS
from ipu_emu.ipu import Ipu as _Ipu
from ipu_emu.ipu_config import DEFAULT_DS_CR as _DEFAULT_DS_CR
from ipu_emu.ipu_state import DEFAULT_CYCLE_LIMIT as _DEFAULT_CYCLE_LIMIT
from ipu_emu.ipu_state import IpuState as _IpuState
from ipu_emu.run_clock import RunClock as _RunClock
from ipu_emu.run_control import RunControl
from ipu_emu.run_status import RunResult, RunState, Stats, Status
from ipu_emu.trace import EMULATOR_VERSION as _EMULATOR_VERSION
from ipu_emu.trace import TraceWriter, read_trace
from ipu_emu.trace import trace_header as _trace_header
from ipu_emu.xmem_access import ADDRESS_OPERANDS as _ADDRESS_OPERANDS
from ipu_emu.xmem_access import XmemAccess
from ipu_emu.xmem_access import XmemAccessObserver as _XmemAccessObserver
from ipu_isa.codec.word import DecodedWord, unpack_program, word_bytes
from ipu_isa.constants import CR_READ_ONLY_INITIAL_VALUES
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.view import isa

__all__ = [
    "ADDRESS_OPERANDS",
    "API_VERSION",
    "DEFAULT_CYCLE_LIMIT",
    "DEFAULT_DS_CR",
    "EMULATOR_VERSION",
    "AliasProfile",
    "ConfigurationError",
    "DebugAction",
    "DebugCallback",
    "ReferenceModel",
    "RunControl",
    "RunResult",
    "RunState",
    "Stats",
    "Status",
    "TraceWriter",
    "XmemAccess",
    "read_trace",
    "xmem_rows",
]

#: The version of this API (Q11).
API_VERSION = "2.3.0"

#: The cycle limit of a run given none; a run that reaches it faults F-9 (2.3.0).
DEFAULT_CYCLE_LIMIT: Final[int] = _DEFAULT_CYCLE_LIMIT

#: The CR whose low half (``CR15.L``) holds the default DS after a reset (2.3.0).
DEFAULT_DS_CR: Final[int] = _DEFAULT_DS_CR

#: This model's version, as a trace header's ``emulator_version`` names it (2.3.0).
EMULATOR_VERSION: Final[str] = _EMULATOR_VERSION

#: The (base CR, offset LR) operand names of the instructions that address an
#: XMEM row, as an :class:`~ipu_emu.xmem_access.XmemAccess` reports them: the
#: LOAD slot's ``base`` and ``offset``, then the AaQ slot's ``table_id`` and
#: ``table_offset`` (2.3.0).
ADDRESS_OPERANDS: Final[tuple[tuple[str, str], ...]] = _ADDRESS_OPERANDS

#: What :meth:`ReferenceModel.debug_run` calls at each stop: ``callback(model,
#: cycles)``, with the model itself and the words retired so far; it returns
#: the :class:`~ipu_emu.emulator.DebugAction` to take (2.3.0).
DebugCallback: TypeAlias = "Callable[[ReferenceModel, int], DebugAction]"


class ReferenceModel:
    """One IPU, as the RTL verification sees it.

    Args:
        fmt: The run mode's element format to start in, ``NX8`` (the
            default) or ``FP32`` (:meth:`reset` changes it; 2.0.0 removed the
            other formats, ADR 0007).
    """

    def __init__(self, fmt: ElementFormat = ElementFormat.NX8) -> None:
        self._state = _IpuState(fmt=fmt)
        self._ipu = _Ipu(self._state)
        self._collector = _CommitCollector(self._state)
        self._started = False
        # True while debug_run's callback runs: the model is stopped between
        # words and the host may write registers, XMEM and the PC.
        self._at_stop = False

    # -- setup ---------------------------------------------------------------

    def reset(self, fmt: ElementFormat) -> None:
        """Reset the model. The loaded program stays.

        Registers and XMEM go to their reset values (``CR15.L`` holds the
        default DS), the PC to 0, every fault is enabled with no sticky flag,
        and the arithmetic flags and the statistics clear. Record numbering
        restarts at 0.

        Args:
            fmt: The element format to run in.

        Raises:
            ConfigurationError: *fmt* is no element format, or it is NX8 and
                the loaded program uses ``ACTIVATE.EXACT`` (FP32 only), or it
                is called at a :meth:`debug_run` stop. The model is left as it
                was.
        """
        self._not_at_stop()
        self._state.reset(fmt)
        self._ipu.cycle.reset()
        self._new_collector()
        self._started = False

    def load_program(self, words: bytes | Sequence[int]) -> None:
        """Load a program, only while halted. The PC goes to 0 and record
        numbering restarts at 0.

        Args:
            words: A program file's bytes (``ipu-as`` ``.bin``), or its words
                as unsigned ints.

        Raises:
            ConfigurationError: The model is running or faulted (after a
                fault, :meth:`reset` first); the bytes are not whole words; a
                word is wider than the instruction word; the program is
                larger than IMEM; or the model runs in NX8 mode and the
                program uses the FP32-only ``ACTIVATE.EXACT`` (2.0.0).
        """
        self._writable()
        decoded: list[dict[str, int]]
        if isinstance(words, (bytes, bytearray)):
            width = word_bytes()
            if len(words) % width:
                raise ConfigurationError(
                    f"a program file is whole {width}-byte words; this one has {len(words)} bytes"
                )
            decoded = [*unpack_program(bytes(words))]
        else:
            bits = isa().layout.word_bits()
            for word in words:
                if isinstance(word, bool) or not isinstance(word, int) or not 0 <= word < 1 << bits:
                    raise ConfigurationError(f"{word!r} is not an unsigned {bits}-bit word")
            decoded = [DecodedWord.from_word(word) for word in words]
        _load_program(self._state, decoded)
        self._state.program_counter = 0
        self._state.halt = None
        self._state.quit_requested = False
        self._state.stats.reset()
        self._new_collector()
        self._started = False

    def set_fault_enable(self, fault: FaultId, enabled: bool) -> None:
        """Set or clear a fault's enable bit (IPU-FLT-5).

        Args:
            fault: The fault.
            enabled: Whether it halts the IPU.

        Raises:
            ConfigurationError: Clearing F-2 to F-6, whose disabled behaviour
                is not defined (OQ-2), or a call at a :meth:`debug_run` stop
                (2.3.0: an enable bit is set up before a run, not inside one).
        """
        self._not_at_stop()
        self._state.faults.set_enabled(fault, enabled)

    def element_format(self) -> ElementFormat:
        """The element format the model runs in (2.3.0): the constructor's,
        or the last :meth:`reset`'s."""
        fmt: ElementFormat = self._state.fmt
        return fmt

    def read_imem(self, pc: int) -> int | None:
        """The IMEM word at *pc*, as an unsigned int (2.3.0).

        Args:
            pc: The word's address in IMEM.

        Returns:
            The word a :meth:`load_program` wrote there (a later, shorter
            program leaves it), or ``None`` when no program wrote one.

        Raises:
            ConfigurationError: *pc* is outside IMEM.
        """
        word = self._state.inst_mem[_check_pc(pc, past_imem=False, what="IMEM has words")]
        return None if word is None else DecodedWord(word).to_word()

    # -- registers and XMEM --------------------------------------------------

    def read_register(self, name: str, index: int = 0) -> int | bytes:
        """Read one register.

        Args:
            name: The bank, as ``ipu_isa`` names it (``lr``, ``cr``, ``r``,
                ``r_acc``, ...).
            index: The register within the bank.

        Returns:
            An unsigned int for ``lr`` and ``cr``; the register's bytes for
            the others.

        Raises:
            ConfigurationError: No such bank or index.
        """
        definition, size = _register(name, index)
        data = bytes(self._state.regfile.view(name)[index * size : (index + 1) * size])
        return data if definition["vector"] else int.from_bytes(data, "little")

    def write_register(self, name: str, value: int | bytes, index: int = 0) -> None:
        """Write one register, only while halted.

        Args:
            name: The bank, as for :meth:`read_register`.
            value: An unsigned 32-bit int for ``lr`` and ``cr``; exactly the
                register's bytes for the others.
            index: The register within the bank.

        Raises:
            ConfigurationError: The model is running or faulted; the register
                is read-only to the host (CR0, CR1); no such bank or index; or
                *value* does not fit the register.
        """
        self._host_writable()
        definition, size = _register(name, index)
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
        """Write *data* from byte *offset* of a vector bank, only while halted
        (2.3.0), as a ``RegWrite`` names a vector write; other bytes keep.

        Args:
            name: The bank, as for :meth:`read_register`; not ``lr`` or ``cr``.
            offset: The first byte, counted from the bank's first register.
            data: The bytes.

        Raises:
            ConfigurationError: The model is running or faulted; no such vector
                bank; or the range is outside the bank.
        """
        self._host_writable()
        size = _vector_bank_bytes(name)
        if offset < 0 or offset + len(data) > size:
            raise ConfigurationError(
                f"{name}[{offset}:{offset + len(data)}] is outside the bank's {size} bytes"
            )
        self._state.regfile.mutable(name, offset, len(data))[:] = bytes(data)

    def write_pc(self, pc: int) -> None:
        """Set the PC (2.3.0): the next word is fetched there. Only before the
        first word after a :meth:`reset` or :meth:`load_program`, or at a
        :meth:`debug_run` stop; a model that halted after running (a ``HALT``
        word, or a debugger quit past IMEM) is not resumed by a new PC.

        Args:
            pc: A word of IMEM, or the IMEM depth (past IMEM: a
                :meth:`debug_run` callback that sets it and quits halts the model).

        Raises:
            ConfigurationError: The model is running or faulted; it halted
                after running (reset or load a program first); or *pc* is not
                0 to the IMEM depth.
        """
        self._host_writable()
        if not self._at_stop and self._started and self.status.state is RunState.HALTED:
            raise ConfigurationError(
                "the PC of a model that halted after running is not written: "
                "reset or load a program first"
            )
        self._state.program_counter = _check_pc(pc, past_imem=True, what="a PC is")

    def read_xmem(self, address: int, size: int) -> bytes:
        """Read XMEM.

        Args:
            address: The first byte.
            size: The number of bytes.

        Returns:
            The bytes.

        Raises:
            ConfigurationError: The range is outside XMEM.
        """
        return self._state.xmem.snapshot_bytes(address, size)

    def write_xmem(self, address: int, data: bytes) -> None:
        """Write XMEM, only while halted.

        Args:
            address: The first byte.
            data: The bytes.

        Raises:
            ConfigurationError: The model is running or faulted, or the range
                is outside XMEM.
        """
        self._host_writable()
        self._state.xmem.write_address(address, bytes(data))

    def read_xmem_metadata(self, address: int) -> int:
        """The 16-bit metadata word of the 128-byte XMEM unit at *address*
        (2.0.0, ADR 0007).

        Args:
            address: The unit's first byte, a multiple of 128.

        Returns:
            The word; 0 when it was never written.

        Raises:
            ConfigurationError: *address* is outside XMEM or not unit-aligned.
        """
        return self._state.xmem.snapshot_metadata(address)

    def write_xmem_metadata(self, address: int, word: int) -> None:
        """Write the metadata word of the 128-byte XMEM unit at *address*,
        only while halted (2.0.0, ADR 0007). The unit's bytes are unchanged.

        Args:
            address: The unit's first byte, a multiple of 128.
            word: The unsigned 16-bit word.

        Raises:
            ConfigurationError: The model is running or faulted; *address* is
                outside XMEM or not unit-aligned; *word* is not 16-bit unsigned.
        """
        self._host_writable()
        self._state.xmem.write_metadata(address, word)

    # -- running -------------------------------------------------------------

    def observe_xmem_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """Report every XMEM read the program makes (1.4.0): ``callback(address,
        size)`` in bytes, as each word reads. A commit record carries the
        word's writes only; a viewer that shows its reads (the Cycle
        Inspector) takes them from here. Host accesses (:meth:`read_xmem`,
        :meth:`write_xmem`) are not reported.

        Returns:
            A function that stops the reports.
        """

        def observe(kind: str, address: int, size: int, data: object) -> None:
            if kind == "read" and size:
                callback(address, size)

        detach: Callable[[], None] = self._state.xmem.add_observer(observe)
        return detach

    def observe_xmem_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """Report every XMEM write (2.3.0): ``callback(address, size)`` in
        bytes, as each is made, the program's and the host's
        (:meth:`write_xmem`) alike. A debugger that shows the row the AaQ
        stage stored last takes it from here. Metadata writes are not
        reported.

        Returns:
            A function that stops the reports.
        """

        def observe(kind: str, address: int, size: int, data: object) -> None:
            if kind == "write":
                callback(address, size)

        detach: Callable[[], None] = self._state.xmem.add_observer(observe)
        return detach

    def observe_xmem_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        """Report every XMEM row the program reads or writes (2.1.0), with the
        registers that addressed it: ``callback(access)`` with an
        :class:`~ipu_emu.xmem_access.XmemAccess` (the base CR and the offset
        LR, their numbers and values), as each op issues, so an access that
        faults F-6 is reported too. Unlike :meth:`observe_xmem_reads`, it
        names the table an access belongs to (its base CR) and the row within
        it (the offset). Host accesses are not reported.

        Returns:
            A function that stops the reports.
        """
        detach: Callable[[], None] = self._state.add_cycle_observer(
            _XmemAccessObserver(callback, self._state)
        )
        return detach

    def bind_tables(self, tables: Mapping[int, tuple[int, int]] | None) -> None:
        """Bind the table set, only while halted (2.2.0).

        With a table set bound, a CR named by ``LD.MULT``, ``LD.MULT.CYCLIC``
        or ``LD.MASK`` as ``base``, or by ``LD.LUT``, ``ACTIVATE.QUANTIZE`` or
        ``ACTIVATE.EXACT`` as ``table_id``, holds a table ID (0-15) and not a
        row. The access is row ``first_row + LR[offset]`` of that table. An ID
        that is not bound, or an offset outside the table's rows, faults F-6
        (any CR may name a table, CR0, CR1 and CR15 included). With none bound
        (the reset state) a CR holds a flat row and the access is row
        ``CR + LR[offset]``. :meth:`reset` unbinds the set; :meth:`load_program`
        keeps it.

        Args:
            tables: Table ID -> ``(first_row, row_count)``, or ``None`` to
                unbind. IDs are 0-15; a table's rows lie inside XMEM in the
                running element format, and tables may overlap. The mapping is
                copied.

        Raises:
            ConfigurationError: The model is running or faulted, an ID is not
                0-15, a table has no rows or reaches outside XMEM.
        """
        self._writable()
        if tables is None:
            self._state.table_map = None
            return
        self._state.table_map = _checked_table_set(self._state, tables)

    def tables(self) -> Mapping[int, tuple[int, int]] | None:
        """The bound table set as :meth:`bind_tables` took it (2.2.0), a copy,
        or ``None`` when none is bound."""
        tables = self._state.table_map
        return None if tables is None else dict(tables)

    def table_row(self, table_id: int, offset: int) -> int:
        """The XMEM row an access names whose CR holds *table_id* and whose
        offset LR holds *offset*, resolved as :meth:`bind_tables` says (2.3.0).

        Args:
            table_id: The CR's value: a table ID, or a row when no table set
                is bound.
            offset: The LR's value.

        Returns:
            The row, in the running element format.

        Raises:
            ConfigurationError: The access would fault F-6, for the reason given.
        """
        fault = _table_row_check(self._state, table_id, offset)
        if fault is not None:
            raise ConfigurationError(fault[1])
        row: int = _table_row(self._state, table_id, offset)
        return row

    def step(self) -> CommitRecord:
        """Run one word. A BREAK slot never stops it (Q39): the word retires.
        A step has no cycle limit (F-9 is :meth:`run`'s); its word counts
        toward the statistics' cycles.

        Returns:
            The word's commit record; its ``outcome`` is ``retired``, ``halt``
            or ``fault`` (never ``break``), and its ``cycle`` counts the words
            since the last :meth:`reset` or :meth:`load_program`.

        Raises:
            ConfigurationError: The model is faulted (IPU-FLT-7: reset first),
                or stopped after a HALT word or past IMEM (reset or load a
                program first).
        """
        self._steppable()
        clock = _RunClock(self._state)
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

    def run(self, max_cycles: int | None = None, *, trace: TraceWriter | None = None) -> RunResult:
        """Step until a HALT word, a fault, or the cycle limit (fault F-9).

        Args:
            max_cycles: The cycle limit of this run: ``None`` keeps the
                model's, 0 disables it.
            trace: Where to write each word's commit record, as it retires;
                ``None`` keeps none. Its records number from 0 (the schema's
                ``cycle``: records before this one in the trace).

        Returns:
            The status the run stopped in and the words it retired.

        Raises:
            ConfigurationError: As :meth:`step`.
        """
        self._steppable()
        clock = _RunClock(self._state, max_cycles)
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
        callback: DebugCallback,
        break_on_entry: bool = False,
        *,
        max_cycles: int | None = None,
        control: RunControl | None = None,
    ) -> RunResult:
        """Run as :meth:`run` does, stopping for a debugger (1.3.0).

        For tools such as ``ipu_debug``: at each stop (a breakpoint or run
        target in *control*, a ``BREAK`` slot that fires, a step, or the
        entry when *break_on_entry*) it calls ``callback(model, cycles)``
        (:data:`DebugCallback`) with this model and the words retired so far,
        and the callback's :class:`~ipu_emu.emulator.DebugAction` says whether
        to continue, step or quit (2.3.0; before, it received the emulator's
        internal state). At a stop the model is between words. The callback
        may call every read (``status``, :meth:`read_register`,
        :meth:`read_imem`, :meth:`read_xmem`, :meth:`read_xmem_metadata`,
        :meth:`element_format`, :meth:`tables`, :meth:`table_row`,
        :meth:`stats`, the fault and arithmetic flags, :meth:`alias_profile`,
        :meth:`trace_header`); the host writes :meth:`write_register`,
        :meth:`write_register_bytes`, :meth:`write_pc`, :meth:`write_xmem` and
        :meth:`write_xmem_metadata`, as while halted; and the
        ``observe_xmem_*`` methods, whose reports start with the next word.
        Every other method (:meth:`reset`, :meth:`load_program`,
        :meth:`set_fault_enable`, :meth:`bind_tables`,
        :meth:`attach_alias_profile`, :meth:`step`, :meth:`run`,
        :meth:`debug_run`) raises ``ConfigurationError`` there.

        The run reads *control*'s ``breakpoints`` and ``run_target`` when it
        starts and after each callback returns, and reports to it at each
        stop (``RunControl.report_stop``, before the callback) and once at
        its end (``RunControl.report_end``); never per word.

        Args:
            callback: Called at each stop; returns a ``DebugAction``.
            break_on_entry: Stop before the first word.
            max_cycles: The cycle limit of this run, as for :meth:`run`.
            control: The breakpoints and run target to honour, shared with a
                debugger frontend (:class:`~ipu_emu.run_control.RunControl`,
                which the run also tells why it stopped and the last word it
                retired); a fresh one when ``None``.

        Returns:
            The status the run stopped in, the words it retired, and
            ``quit``: whether the callback returned ``QUIT`` or Ctrl-C ended
            the run. A Ctrl-C at a stop leaves the model between words; one
            during a word may leave it partly done, and a later step or run
            re-runs it from the start (its finished part applies twice, and
            the statistics other than ``cycles`` may already count it), so
            :meth:`reset` or :meth:`load_program` when results must be
            exact. A ``QUIT`` pauses the model where it stopped (``RUNNING``): a later
            step or run carries on from that PC. A callback that also moves
            the PC past IMEM (``ipu_debug``'s quit) leaves the model
            ``HALTED`` there: the host may write again, and stepping needs
            :meth:`reset` or :meth:`load_program`. A callback that moves the
            PC past IMEM without ``QUIT`` leaves the model ``RUNNING`` there:
            its next fetch faults F-2.

        Raises:
            ConfigurationError: As :meth:`step`.
        """
        self._steppable()
        before = self._state.stats.total_cycles if self._started else 0
        quit = False

        def stop(state: object, cycles: int) -> DebugAction:
            self._at_stop = True
            try:
                return callback(self, cycles)
            finally:
                self._at_stop = False

        try:
            cycles = _run_with_debug(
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
        """Profile the ISA aliases of every later step or run into *profile*
        (1.3.0); only while halted. A profile belongs to one model; attaching
        another profile detaches the one before.

        The model fills the profile, a plain-data result (2.3.0): once each
        :meth:`step`, :meth:`run` or :meth:`debug_run` returns,
        ``profile.to_dict()`` reports every word stepped or run since the
        attachment, and its metadata holds the caller's names with the
        model's ``mode`` and ``dtype``. A backend that measures the aliases
        itself writes the report with ``AliasProfile.fill()`` then; this
        model records into the profile as it runs.

        Args:
            profile: A new ``AliasProfile``, or the one attached before.

        Raises:
            ConfigurationError: The model is running or faulted, or at a
                :meth:`debug_run` stop; *profile* is no ``AliasProfile``, was
                filled with ``AliasProfile.fill()``, or already records
                another model.
        """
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
        self._ipu = _Ipu(self._state)  # the engine binds the profile's observer when built

    def alias_profile(self) -> AliasProfile | None:
        """The attached alias profile, or ``None`` (1.3.0).

        Returns:
            The profile :meth:`attach_alias_profile` attached.
        """
        profile: AliasProfile | None = self._state.alias_profile
        return profile

    def stats(self) -> Stats:
        """A snapshot of the run statistics (1.1.0).

        Returns:
            The counters since the last :meth:`reset` or
            :meth:`load_program`.
        """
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
        """Whether a fault's enable bit is set (IPU-FLT-5; 1.2.0).

        Args:
            fault: The fault.

        Returns:
            True when the bit is set (a modelled fault then halts the IPU).

        Raises:
            ConfigurationError: *fault* is no ``FaultId``.
        """
        if not isinstance(fault, FaultId):
            raise ConfigurationError(f"{fault!r} is no FaultId")
        return self._state.faults.enable[fault]

    def fault_flags(self) -> frozenset[FaultId]:
        """The sticky fault flags (1.2.0): every fault that happened since the
        last :meth:`reset`, whether it halted or, with its enable bit clear,
        did not. A run does not clear them.

        Returns:
            The faults whose flag is set.
        """
        return frozenset(self._state.faults.sticky)

    def arith_flags(self) -> frozenset[ArithmeticEvent]:
        """The sticky arithmetic-event flags (E04-23; 1.2.0), since the last
        :meth:`reset`.

        Returns:
            The events whose flag is set.
        """
        return frozenset(self._state.arith_flags)

    def trace_header(self) -> dict[str, Any]:
        """The header of a trace of the loaded program (1.2.0), for
        :class:`TraceWriter`.

        Returns:
            The ``trace.v1.json`` header: schema version, ISA digest, element
            format, program digest and emulator version.
        """
        return _trace_header(self._state)

    @property
    def status(self) -> Status:
        """The run state, PC and (when faulted) the fault."""
        return _run_status(self._state, self._started)

    # -- helpers -------------------------------------------------------------

    def _new_collector(self) -> None:
        self._collector.close()
        self._collector = _CommitCollector(self._state)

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
        """Halted, or stopped in :meth:`debug_run`: the host may write
        registers, XMEM and the PC."""
        if self._at_stop:
            return
        state = self.status.state
        if state is not RunState.HALTED:
            raise ConfigurationError(
                f"the host writes only while the model is halted; it is {state.value}"
            )

    def _steppable(self) -> None:
        self._not_at_stop()
        _check_steppable(self._state, self.status)


def xmem_rows(fmt: ElementFormat) -> int:
    """The XMEM rows a program can address in *fmt* (2.3.0): the first 16384
    in NX8, all of XMEM in FP32; a row past them faults F-6.

    Args:
        fmt: The element format.

    Returns:
        The row count.
    """
    return _XMEM_ADDRESSABLE_ROWS if _is_wide_format(fmt) else _EIGHT_BIT_ROWS
