"""The Rust backend of :class:`~ipu_emu.reference.ReferenceModel`
(planning/rust-port, phase 1).

:class:`RustModel` drives ``ipu_emu._native``, the extension built from
``src/ipu-emu/rust``. It does what each ``ReferenceModel`` method's docstring
says, with the same results as the Python backend, bit for bit (D2, D11), for
what it has ported: loading, stepping and running programs whose every
instruction has a Rust handler, their status, statistics and flags, reset, the
fault enables, IMEM reads, the registers and the PC, XMEM and its metadata,
the table set, the XMEM observers, ``debug_run`` with its ``RunControl``, and
the alias profile (:mod:`ipu_emu.rust_alias`). Like the Python backend, a
model with no program loaded runs IMEM's empty words as idle words up to its
end, then faults F-2. ``load_program`` of a program that uses an instruction
with no handler raises :class:`~ipu_emu.errors.NotYetPortedError` and changes
nothing. The host's arguments are checked by the same functions as on the
Python backend (:mod:`ipu_emu.host_access`, :mod:`ipu_emu.xmem`,
:mod:`ipu_emu.geometry`), so a refusal reads the same.

A run stays in Rust: no Python object is made per word unless a trace or an
alias profile asks for the records, which cross a few thousand at a time, or
an XMEM observer is attached. A debug run returns to Python only at its stops
(and, profiled or observed, to hand its records or events over). Either takes
Ctrl-C between words, as Python does, and releases the GIL while it runs.

The XMEM observers hear what they hear on the Python backend, in the same
order, but after the word (:mod:`ipu_emu.rust_xmem`).

The alias profile differs from the Python backend's in three ways
(reference-model-api.md, Backends): the model fills it when each ``step``,
``run`` or ``debug_run`` returns, so a ``debug_run`` callback reads it as it
was when the run started; a profile the model replaced keeps its report, so
it is filled and cannot be attached again; and its report's metadata is a
copy made at the last fill.

The private ``_native_*`` functions run the port's numerics (the
activations, NX8 coding and FP32 lane arithmetic) a batch at a time. They are
test-only, not part of this module's surface: the tests that hold the numerics
bit-exact with ``ipu_emu.activations``, ``ipu_emu.numerics`` and
``ipu_isa.nx8`` (#344) call them here, so Python still reaches Rust only
through this module.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import operator
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt

from ipu_emu.activations import ActivationParams
from ipu_emu.alias_profile import AliasProfile
from ipu_emu.commit import CommitRecord, FaultInfo, Outcome, RegWrite, SlotOp
from ipu_emu.emulator import DebugAction
from ipu_emu.errors import ConfigurationError, CrContentError, EmulatorFault, NotYetPortedError
from ipu_emu.geometry import table_row_fault
from ipu_emu.host_access import (
    check_pc,
    checked_tables,
    register,
    register_write,
    vector_bank_write,
)
from ipu_emu.ipu_state import DEFAULT_CYCLE_LIMIT, check_format
from ipu_emu.program_file import program_words
from ipu_emu.run_control import RunControl
from ipu_emu.run_status import RunResult, RunState, Stats, Status
from ipu_emu.rust_alias import RustAliasProfiler, check_profilable
from ipu_emu.rust_xmem import RustXmemObservers
from ipu_emu.stats import RunStats
from ipu_emu.trace import TraceWriter, program_trace_header
from ipu_emu.xmem import check_metadata_word, check_xmem_range, metadata_unit
from ipu_emu.xmem_access import XmemAccess
from ipu_isa.codec.word import DecodedWord, pack_program
from ipu_isa.errors import IsaValueError
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.formats import FORMATS, ElementFormat
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.nx8 import EncodedRow, Nx8Format

try:  # built by //src/ipu-emu/rust; absent in a plain checkout
    from ipu_emu import _native
except ImportError:  # pragma: no cover - depends on the build, not the code
    _native = None  # type: ignore[assignment]

__all__ = ["RustModel"]

#: The largest limit the extension takes; a run cannot reach it.
_I64_MAX = (1 << 63) - 1
#: The largest PC the extension takes.
_U32_MAX = (1 << 32) - 1

#: An op of a native record: (slot, mnemonic, ((operand, value), ...), emulator_only).
_NativeOp = tuple[str, str, list[tuple[str, int]], bool]
#: A register write of a native record: (bank, index, value, None) of a
#: scalar register, (bank, offset, None, data) of a vector one.
_NativeWrite = tuple[str, int, int | None, bytes | None]
#: A native record: (cycle, pc_before, pc_after, ops, reg_writes, outcome,
#: (F-n's n, pc) or None).
_NativeRecord = tuple[
    int, int, int, list[_NativeOp], list[_NativeWrite], str, tuple[int, int] | None
]


def _record(native: _NativeRecord) -> CommitRecord:
    cycle, pc_before, pc_after, ops, writes, outcome, fault = native
    slots = tuple(SlotOp(slot, mnemonic, dict(fields), emu) for slot, mnemonic, fields, emu in ops)
    reg_writes = tuple(
        RegWrite(bank, index=at, value=value)
        if data is None
        else RegWrite(bank, offset=at, data=data)
        for bank, at, value, data in writes
    )
    info = None if fault is None else FaultInfo(FaultId(fault[0]).label, fault[1])
    return CommitRecord(
        cycle,
        pc_before,
        pc_after,
        slots,
        reg_writes,
        outcome=_outcome(outcome),
        fault=info,
    )


def _imem_word(raw: bytes) -> int:
    """An IMEM entry's word as ``read_imem`` returns it: decoded and encoded
    again, as the Python backend keeps it."""
    return DecodedWord.from_word(int.from_bytes(raw, "little")).to_word()


def _outcome(name: str) -> Outcome:
    if name in ("retired", "break", "halt", "fault"):
        return name  # type: ignore[return-value]  # checked against Outcome's values
    raise ValueError(f"the Rust model returned outcome {name!r}")


def _limit(max_cycles: object) -> int | None:
    """A run's cycle limit as the extension takes it, as Python's run clock
    reads it (``limit and cycles >= limit``): a falsy limit is none, any
    negative one faults F-9 before the first word, and a fractional one at
    the first whole count past it.

    Raises:
        TypeError: As Python's first word raises it, for a limit that does
            not compare with an int.
    """
    if max_cycles is None:
        return None
    if not max_cycles:
        return 0
    _ = 0 >= max_cycles  # type: ignore[operator]  # Python's TypeError, if any
    try:
        count = operator.index(max_cycles)  # type: ignore[arg-type]
    except TypeError:
        if max_cycles < 0:  # type: ignore[operator]
            return -1
        try:
            count = math.ceil(max_cycles)  # type: ignore[call-overload]
        except (OverflowError, ValueError):
            return 0  # infinity or NaN: no count reaches it
    return -1 if count < 0 else min(count, _I64_MAX)


def _pcs(values: Iterable[object]) -> list[int]:
    """The PCs among *values* that a word's PC can equal (``pc in values``
    in Python): every value equal to an int in the extension's range."""
    pcs = []
    for value in values:
        try:
            pc = int(value)  # type: ignore[call-overload]
            if pc == value and 0 <= pc <= _U32_MAX:
                pcs.append(pc)
        except (TypeError, ValueError, OverflowError):
            continue
    return pcs


def _element_bytes(fmt: ElementFormat) -> int:
    return FORMATS[fmt].element_bytes


@contextmanager
def _native_errors() -> Iterator[None]:
    """The extension's errors as this package's (``ipu_emu._native``'s
    docstring). Wrap only a call into the extension: a ``ValueError`` or
    ``NotImplementedError`` raised by Python code inside the block would be
    taken for the extension's."""
    try:
        yield
    except NotImplementedError as error:
        if len(error.args) != 3:  # not the extension's (slot, mnemonic, pc)
            raise
        slot, mnemonic, pc = error.args
        raise NotYetPortedError(f"{slot} {mnemonic}", slot=slot, mnemonic=mnemonic, pc=pc) from None
    except ValueError as error:
        if error.args[1:] == ("CrContentError",):  # a word's check phase refused it
            raise CrContentError(error.args[0]) from None
        raise ConfigurationError(str(error)) from None


class RustModel:
    """One IPU, emulated in Rust.

    Args:
        fmt: The element format to start in.

    Raises:
        ConfigurationError: This build has no Rust extension.
    """

    def __init__(self, fmt: ElementFormat) -> None:
        if _native is None:
            raise ConfigurationError(
                "the Rust backend is not built: run under Bazel (//src/ipu-emu:ipu_emu_lib)"
            )
        self._fmt = check_format(fmt)
        self._native = _native.NativeModel(DEFAULT_CYCLE_LIMIT, _element_bytes(self._fmt))
        self._tables: dict[int, tuple[int, int]] | None = None
        self._xmem = RustXmemObservers(self._native)
        # Words a run goes in Rust between its returns to Python (None: the
        # extension's; a test sets it).
        self._chunk_words: int | None = None
        # The ``enabled`` value of each set_fault_enable since the last reset,
        # as given: Python's FaultControl stores it unconverted, and
        # fault_enabled returns it (Rust holds a bit).
        self._enables: dict[FaultId, Any] = {}
        # The attached alias profile's recorder (None: no profile, no record kept).
        self._profiler: RustAliasProfiler | None = None

    def load_program(self, words: bytes | Sequence[int]) -> None:
        """See ``ReferenceModel.load_program``."""
        with _native_errors():
            self._native.check_not_at_stop()
            self._native.check_writable()
        decoded = program_words(words)
        if self._profiler is not None:  # before anything changes
            check_profilable(DecodedWord.from_word(word) for word in decoded)
        program = pack_program(decoded)
        with _native_errors():
            self._native.load_program(program)
        if self._profiler is not None:
            self._profiler.forget_program()

    def element_format(self) -> ElementFormat:
        """See ``ReferenceModel.element_format``."""
        return self._fmt

    def step(self) -> CommitRecord:
        """See ``ReferenceModel.step``."""
        profiler = self._profiler
        if profiler is not None:
            profiler.sync()
        with self._xmem.then_deliver(), _native_errors():
            native = self._native.step()
        if profiler is not None:
            profiler.feed((native,))
            profiler.fill()
        return _record(native)

    def run(self, max_cycles: int | None, trace: TraceWriter | None) -> RunResult:
        """See ``ReferenceModel.run``. The run goes a chunk at a time in
        Rust: Ctrl-C raises ``KeyboardInterrupt`` between words, as in Python,
        and a traced or profiled run hands its records over every few
        thousand words, so that it holds a bounded number. With an XMEM
        observer attached, each chunk's events are delivered after it; a
        callback that resets the model or loads a program ends the run."""
        with _native_errors():
            self._native.check_not_at_stop()
        try:
            limit = _limit(max_cycles)
        except TypeError:
            with _native_errors():
                self._native.run_begin(0)  # Python's checks and run start
            raise
        profiler = self._profiler
        keep = trace is not None or profiler is not None
        if profiler is not None:
            profiler.sync()
        with _native_errors():
            self._native.run_begin(limit)
        numbering = itertools.count()  # the trace's record numbers
        cycles = 0
        try:
            while self._native.running():  # until it ends, or a callback resets the model
                with self._xmem.then_deliver(), _native_errors():
                    done = self._native.run_more(keep, self._chunk_words)
                self._drain(trace, numbering)
                cycles = cycles if done is None else done
        finally:
            self._drain(trace, numbering)
            if profiler is not None:
                profiler.fill()
        return RunResult(self.status, cycles)

    def _drain(self, trace: TraceWriter | None, numbering: Iterator[int]) -> None:
        """Hand the records the run kept to the profiler and the trace."""
        records = self._native.take_records()
        if self._profiler is not None:
            self._profiler.feed(records)
        if trace is not None:
            for native in records:
                trace.write(dataclasses.replace(_record(native), cycle=next(numbering)))

    @property
    def status(self) -> Status:
        """See ``ReferenceModel.status``."""
        state, pc, fault = self._native.status()
        return Status(RunState(state), pc, None if fault is None else FaultId(fault))

    def stats(self) -> Stats:
        """See ``ReferenceModel.stats``."""
        cycles, mult, acc, reads, writes, lane_ops, identity = self._native.stats()
        # The ratios are RunStats' own properties, so they are the same floats.
        run = RunStats(
            total_cycles=cycles,
            mult_lane_ops=lane_ops,
            mult_identity_lane_ops=identity,
        )
        return Stats(
            cycles=cycles,
            mult_active_cycles=mult,
            acc_active_cycles=acc,
            xmem_reads=reads,
            xmem_writes=writes,
            mult_lane_ops=lane_ops,
            mult_identity_lane_ops=identity,
            lane_occupancy=run.lane_occupancy,
            effective_mac_utilization=run.effective_mac_utilization,
        )

    def reset(self, fmt: ElementFormat) -> None:
        """See ``ReferenceModel.reset``. (A loaded program has no
        ``ACTIVATE.EXACT``, the one FP32-only instruction: Rust has not ported it.)"""
        with _native_errors():
            self._native.check_not_at_stop()
        checked = check_format(fmt)
        with _native_errors():
            self._native.reset(_element_bytes(checked))
        self._enables.clear()
        self._fmt = checked
        self._tables = None

    def set_fault_enable(self, fault: FaultId, enabled: bool) -> None:
        """See ``ReferenceModel.set_fault_enable``."""
        with _native_errors():
            self._native.check_not_at_stop()
        hash(fault)  # as in Python, which keys a dict by it: TypeError if unhashable
        try:
            fid = FaultId(fault)
        except (ValueError, TypeError):
            return  # as in Python: an enable bit of no fault is never read
        # Rust refuses to clear F-2 to F-6 with FaultControl's message.
        with _native_errors():
            self._native.set_fault_enable(fid.value, bool(enabled))
        self._enables[fid] = enabled

    def fault_enabled(self, fault: FaultId) -> bool:
        """See ``ReferenceModel.fault_enabled``."""
        if not isinstance(fault, FaultId):
            raise ConfigurationError(f"{fault!r} is no FaultId")
        enabled: bool = self._enables.get(fault, self._native.fault_enabled(fault.value))
        return enabled

    def fault_flags(self) -> frozenset[FaultId]:
        """See ``ReferenceModel.fault_flags``."""
        return frozenset(FaultId(fault) for fault in self._native.fault_flags())

    def arith_flags(self) -> frozenset[ArithmeticEvent]:
        """See ``ReferenceModel.arith_flags``."""
        return frozenset(ArithmeticEvent(name) for name in self._native.arith_flags())

    def read_imem(self, pc: int) -> int | None:
        """See ``ReferenceModel.read_imem``."""
        raw = self._native.read_imem(check_pc(pc, past_imem=False, what="IMEM has words"))
        return None if raw is None else _imem_word(raw)

    def read_register(self, name: str, index: int) -> int | bytes:
        """See ``ReferenceModel.read_register``."""
        definition, _ = register(name, index)
        if definition["vector"]:
            return self._native.read_vector(name, index)
        return self._native.read_scalar(name, index)

    def write_register(self, name: str, value: int | bytes, index: int) -> None:
        """See ``ReferenceModel.write_register``."""
        with _native_errors():
            self._native.check_writable()
        offset, data = register_write(name, value, index)
        with _native_errors():
            self._native.write_register_bytes(name, offset, data)

    def write_register_bytes(self, name: str, offset: int, data: bytes) -> None:
        """See ``ReferenceModel.write_register_bytes``."""
        with _native_errors():
            self._native.check_writable()
        vector_bank_write(name, offset, data)
        with _native_errors():
            self._native.write_register_bytes(name, offset, bytes(data))

    def write_pc(self, pc: int) -> None:
        """See ``ReferenceModel.write_pc``."""
        with _native_errors():
            self._native.check_pc_writable()
        self._native.set_pc(check_pc(pc, past_imem=True, what="a PC is"))

    def observe_xmem_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_reads``."""
        return self._xmem.observe_reads(callback)

    def observe_xmem_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_writes``. No instruction Rust runs
        writes XMEM yet: only the host's writes are reported."""
        return self._xmem.observe_writes(callback)

    def observe_xmem_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_accesses``."""
        return self._xmem.observe_accesses(callback)

    def read_xmem(self, address: int, size: int) -> bytes:
        """See ``ReferenceModel.read_xmem``."""
        check_xmem_range("read", address, size)
        with _native_errors():
            data: bytes = self._native.read_xmem(address, size)
        return data

    def write_xmem(self, address: int, data: bytes) -> None:
        """See ``ReferenceModel.write_xmem``. Rust reads ``bytes`` in place
        and copies a ``bytearray`` once; anything else is made ``bytes``
        first, as on the Python backend."""
        with _native_errors():
            self._native.check_writable()
        if not isinstance(data, (bytes, bytearray)):
            data = bytes(data)
        size = len(data)
        check_xmem_range("write", address, size)
        with _native_errors():
            self._native.write_xmem(address, data)
        self._xmem.host_wrote(address, size)

    def read_xmem_metadata(self, address: int) -> int:
        """See ``ReferenceModel.read_xmem_metadata``."""
        metadata_unit(address)
        with _native_errors():
            word: int = self._native.read_xmem_metadata(address)
        return word

    def write_xmem_metadata(self, address: int, word: int) -> None:
        """See ``ReferenceModel.write_xmem_metadata``."""
        with _native_errors():
            self._native.check_writable()
        metadata_unit(address)
        checked = check_metadata_word(word)
        with _native_errors():
            self._native.write_xmem_metadata(address, checked)

    def bind_tables(self, tables: Mapping[int, tuple[int, int]] | None) -> None:
        """See ``ReferenceModel.bind_tables``."""
        with _native_errors():
            self._native.check_not_at_stop()
            self._native.check_writable()
        if tables is None:
            self._native.bind_tables(None)
            self._tables = None
            return
        checked = checked_tables(_element_bytes(self._fmt), tables)
        entries = [(table, first, rows) for table, (first, rows) in checked.items()]
        with _native_errors():
            self._native.bind_tables(entries)
        self._tables = checked

    def tables(self) -> Mapping[int, tuple[int, int]] | None:
        """See ``ReferenceModel.tables``."""
        return None if self._tables is None else dict(self._tables)

    def table_row(self, table_id: int, offset: int) -> int:
        """See ``ReferenceModel.table_row``."""
        detail = table_row_fault(self._tables, _element_bytes(self._fmt), table_id, offset)
        if detail is not None:
            raise ConfigurationError(detail)
        first = table_id if self._tables is None else self._tables[table_id][0]
        return first + offset

    def trace_header(self) -> dict[str, Any]:
        """See ``ReferenceModel.trace_header``."""
        words = (0 if raw is None else _imem_word(raw) for raw in self._native.program_words())
        return program_trace_header(self._fmt, words)

    def debug_run(
        self,
        callback: Callable[[int], DebugAction],
        break_on_entry: bool,
        max_cycles: int | None,
        control: RunControl | None,
    ) -> RunResult:
        """See ``ReferenceModel.debug_run``; *callback* takes the words
        retired so far (the facade passes the model itself).

        The run goes from stop to stop in Rust, and returns to Python only at
        a stop: there it reports to *control*, calls *callback* (no borrow of
        the extension's model is held, so the callback's host writes reach
        it) and reads *control* again. ``ipu_emu.emulator.run_with_debug`` is
        the reference.
        """
        with _native_errors():
            self._native.check_not_at_stop()
        control = control if control is not None else RunControl()
        try:
            limit = _limit(max_cycles)
        except TypeError:
            # Python's run starts, reads the control, raises at its first
            # word and reports the end.
            with _native_errors():
                self._native.debug_begin(0, False, False)
            self._native.debug_finish(False)
            _ = control.breakpoints, control.run_target
            control.report_end(None, None)
            raise
        profiler = self._profiler
        with _native_errors():
            self._native.debug_begin(limit, bool(break_on_entry), profiler is not None)
        interrupted = False
        try:
            if profiler is not None:
                profiler.sync()
            # Read before the run's try, as Python reads them: an error here
            # reports no end.
            pcs = _pcs(control.breakpoints), _pcs((control.run_target,))
            try:
                self._debug_stops(callback, control, *pcs)
            finally:
                last_pc = self._native.debug_last_pc()
                control.report_end(last_pc, self._imem_fields(last_pc))
        except EmulatorFault:
            # As PythonModel.debug_run: a callback that raises EmulatorFault
            # ends the run as if it returned (the fault is not the model's).
            pass
        except KeyboardInterrupt:
            # Ctrl-C ends the run as a quit, as in Python (unless the run had
            # ended already). Rust takes signals only between words.
            interrupted = True
        finally:
            with self._xmem.then_deliver():
                records = self._native.debug_take_records()
                cycles, _, quit = self._native.debug_finish(interrupted)
            if profiler is not None:
                profiler.feed(records)
                profiler.fill()
        return RunResult(self.status, cycles, quit)

    def _profile_records(self) -> None:
        """Show the profiler the words the debug run ran since the last call."""
        if self._profiler is not None:
            self._profiler.feed(self._native.debug_take_records())

    def _debug_stops(
        self,
        callback: Callable[[int], DebugAction],
        control: RunControl,
        breakpoints: list[int],
        target: list[int],
    ) -> None:
        """Run to each stop, report it, call back, carry on; until the run
        ends. *breakpoints* and *target* are the control's, read at the start."""
        keep = self._profiler is not None
        while True:
            with self._xmem.then_deliver(), _native_errors():
                stop = self._native.debug_next_stop(
                    breakpoints, target[0] if target else None, keep
                )
            self._profile_records()
            if stop is None:
                return  # a HALT or a fault
            reasons, cycles, last_pc = stop
            if not reasons:
                continue  # the records were handed over: run on
            control.report_stop(reasons, last_pc, self._imem_fields(last_pc))
            action = callback(cycles)
            quit = action == DebugAction.QUIT
            if not quit and self.status.pc < INST_MEM_WORDS:
                breakpoints, target = _pcs(control.breakpoints), _pcs((control.run_target,))
            if self._profiler is not None:
                self._profiler.sync()  # the callback's register writes
            with _native_errors():
                if self._native.debug_resume(quit, action == DebugAction.STEP):
                    return

    def _imem_fields(self, pc: int | None) -> dict[str, int] | None:
        """IMEM entry *pc* decoded (field name to value), as
        ``RunControl`` reports a word; ``None`` for no PC or an empty entry."""
        raw = None if pc is None else self._native.read_imem(pc)
        return None if raw is None else DecodedWord.from_word(int.from_bytes(raw, "little"))

    def attach_alias_profile(self, profile: AliasProfile) -> None:
        """See ``ReferenceModel.attach_alias_profile``: the checks of
        ``PythonModel.attach_alias_profile``, in its order. The model fills
        the profile (``rust_alias``)."""
        with _native_errors():
            self._native.check_not_at_stop()
            self._native.check_writable()
        if not isinstance(profile, AliasProfile):
            raise ConfigurationError(f"{profile!r} is no AliasProfile")
        current = self._profiler
        bridge = profile.observer
        if bridge is not None and bridge.state is self:
            return  # already attached: it carries on
        # A profile this model fills is filled, yet still attached here: the
        # model it belongs to is checked first.
        if bridge is not None and bridge.state is not None:
            raise ConfigurationError("an AliasProfile belongs to a single model")
        if profile.filled:
            raise ConfigurationError("a filled AliasProfile is a result: attach a new one")
        check_profilable(self._imem_fields(pc) for pc in range(INST_MEM_WORDS))
        if bridge is not None:
            profile.detach()  # its model is gone (collected): the profile is free again
        if current is not None:
            current.detach()  # the replaced profile keeps its report
        self._profiler = RustAliasProfiler(profile, self._native, self._fmt, self)

    def kept_peak(self) -> int:
        """Test hook, not part of ``ReferenceModel``: the most records the
        extension held for Python at once since the last call."""
        return int(self._native.kept_peak())

    def alias_profile(self) -> AliasProfile | None:
        """See ``ReferenceModel.alias_profile``."""
        return None if self._profiler is None else self._profiler.profile


# ---------------------------------------------------------------------------
# Numerics (#344): the Rust port's scalar functions, a batch at a time, for the
# differential tests against ipu_emu.activations, ipu_emu.numerics and
# ipu_isa.nx8. Arrays cross as little-endian bytes.
# ---------------------------------------------------------------------------

#: A batch status: the value is a result.
_STATUS_OK = 0
#: A batch status: Python raises ``OverflowError`` (``math.exp``, ``struct.pack``).
_STATUS_OVERFLOW = 1
#: A batch status: Python raises ``EmulatorError``.
_STATUS_EMULATOR_ERROR = 2

_F64 = np.dtype("<f8")
_U32 = np.dtype("<u4")


def _extension() -> Any:
    if _native is None:
        raise ConfigurationError(
            "the Rust backend is not built: run under Bazel (//src/ipu-emu:ipu_emu_lib)"
        )
    return _native


def _f64_bytes(values: npt.ArrayLike) -> bytes:
    return np.ascontiguousarray(values, dtype=_F64).tobytes()


def _batch(raw: tuple[bytes, bytes]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    values, status = raw
    return np.frombuffer(values, dtype=_F64), np.frombuffer(status, dtype=np.uint8)


def _native_instruction_facts() -> list[tuple[str, str, bool, bool, bool | None]]:
    """Every instruction of the ISA once: (slot, mnemonic, whether Rust runs
    it, whether it has a fault predicate for the check phase, whether it
    writes (``True``) or reads (``False``) an XMEM row, else ``None``).
    Test-only."""
    facts: list[tuple[str, str, bool, bool, bool | None]] = _extension().instruction_facts()
    return facts


def _native_constants() -> dict[str, Any]:
    """The emulator constants Rust holds by hand, by their Python names. Test-only."""
    constants: dict[str, Any] = _extension().emulator_constants()
    return constants


def _native_activation(
    fn_id: int, xs: npt.ArrayLike, params: ActivationParams | None = None
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """``apply_activation(fn_id, x, ...)`` of each ``x``, in Rust.

    Returns:
        The results (0.0 where Python raises) and each one's status
        (:data:`_STATUS_OK` or :data:`_STATUS_OVERFLOW`).
    """
    p = ActivationParams() if params is None else params
    raw = _extension().numerics_activation(
        fn_id, _f64_bytes(xs), p.elu_alpha, p.window_a, p.window_b
    )
    return _batch(raw)


def _native_aaq_activation(
    fn_id: int, xs: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """``apply_aaq_activation(fn_id, x)`` of each ``x``, in Rust; ``generic``
    is the error Python raises with no function declared.

    Returns:
        The results and their statuses (:data:`_STATUS_OK` or
        :data:`_STATUS_EMULATOR_ERROR`).
    """
    return _batch(_extension().numerics_aaq_activation(fn_id, _f64_bytes(xs)))


def _native_aaq_error(fn_id: int, x: float) -> str | None:
    """The ``EmulatorError`` message of ``apply_aaq_activation(fn_id, x)`` in Rust, or ``None``."""
    message: str | None = _extension().numerics_aaq_error(fn_id, x)
    return message


def _native_widen(bits: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """FP32 bit patterns widened to float64, in Rust."""
    raw = _extension().numerics_widen(np.ascontiguousarray(bits, dtype=_U32).tobytes())
    return np.frombuffer(raw, dtype=_F64)


def _native_narrow(xs: npt.ArrayLike) -> npt.NDArray[np.uint32]:
    """float64 values rounded to FP32 bit patterns as numpy's ``astype`` does, in Rust."""
    return np.frombuffer(_extension().numerics_narrow(_f64_bytes(xs)), dtype=_U32)


def _native_pack_f32(xs: npt.ArrayLike) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.uint8]]:
    """float64 values packed as ``struct.pack("<f")`` does, in Rust.

    Returns:
        FP32 bit patterns and statuses (:data:`_STATUS_OVERFLOW` where struct raises).
    """
    bits, status = _extension().numerics_pack_f32(_f64_bytes(xs))
    return np.frombuffer(bits, dtype=_U32), np.frombuffer(status, dtype=np.uint8)


def _native_lanes(op: str, a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The codec's lane ``op`` (``add``, ``sub``, ``mul`` or ``max``) of each pair, in Rust."""
    raw = _extension().numerics_lanes(op, _f64_bytes(a), _f64_bytes(b))
    return np.frombuffer(raw, dtype=_F64)


@contextmanager
def _isa_errors() -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise IsaValueError(str(error)) from None


def _format_args(fmt: Nx8Format) -> tuple[int, int, int, bool]:
    return fmt.sign, fmt.exp_format, fmt.num_bits, fmt.dynamic


def _native_nx8_encode_row(
    values: Sequence[float], fmt: Nx8Format, active: Sequence[bool] | None = None
) -> EncodedRow:
    """``ipu_isa.nx8.encode_row``, in Rust.

    Raises:
        IsaValueError: Where Python raises it, with the same message.
    """
    with _isa_errors():
        elements, scale, dyn, saturated = _extension().nx8_encode_row(
            _f64_bytes(values), *_format_args(fmt), None if active is None else list(active)
        )
    return EncodedRow(elements, scale, dyn, saturated)


def _native_nx8_dynamic_scores(
    values: Sequence[float], num_bits: int = 8, active: Sequence[bool] | None = None
) -> tuple[int, int]:
    """``ipu_isa.nx8.dynamic_scores``, in Rust (``num_bits`` 2-8).

    Raises:
        IsaValueError: Where Python raises it, with the same message.
    """
    with _isa_errors():
        scores: tuple[int, int] = _extension().nx8_dynamic_scores(
            _f64_bytes(values), num_bits, None if active is None else list(active)
        )
    return scores


def _native_nx8_decode(
    codes: bytes, fmt: Nx8Format, scale: int, dynamic_exponent: int = 0
) -> npt.NDArray[np.float64]:
    """``ipu_isa.nx8.decode_element`` of each code, in Rust."""
    raw = _extension().nx8_decode(codes, *_format_args(fmt), scale, dynamic_exponent)
    return np.frombuffer(raw, dtype=_F64)


def _native_nx8_table(fmt: Nx8Format, metadata: int) -> npt.NDArray[np.float64]:
    """``ipu_emu.numerics.nx8_table``, in Rust."""
    return np.frombuffer(_extension().nx8_table(*_format_args(fmt), metadata), dtype=_F64)
