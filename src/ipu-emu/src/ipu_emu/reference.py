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

Two backends implement it (2.4.0, planning/rust-port): the Python emulator
(``ipu_emu.python_model``, the default and the reference) and its Rust port
(``ipu_emu.rust_model``). ``ReferenceModel`` is the only place they meet: the
same calls give the same results on both, bit for bit, for what the Rust
backend has ported; the rest raises :class:`~ipu_emu.errors.NotYetPortedError`
and changes nothing.

Until the steppable engine lands, run control is the emulator's own
(``RunClock``, ``Cycle``); the engine will take it over behind this API.

Names in ``__all__`` defined in other ``ipu_emu`` modules are re-exported: a tool
imports them from here, never from the module that defines them (2.3.0).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, TypeAlias

# Re-exports keep their names: the signatures the contract snapshot pins use them.
from ipu_emu.alias_profile import AliasProfile
from ipu_emu.backend import Backend, ModelBackend, resolve_backend
from ipu_emu.commit import CommitRecord
from ipu_emu.emulator import DebugAction
from ipu_emu.errors import (
    ConfigurationError,
    EmulatorError,
    NotYetPortedError,
    RegisterIndexError,
)
from ipu_emu.geometry import EIGHT_BIT_ROWS as _EIGHT_BIT_ROWS
from ipu_emu.geometry import is_wide_format as _is_wide_format
from ipu_emu.ipu import XMEM_ADDRESSABLE_ROWS as _XMEM_ADDRESSABLE_ROWS
from ipu_emu.ipu_config import DEFAULT_DS_CR as _DEFAULT_DS_CR
from ipu_emu.ipu_state import DEFAULT_CYCLE_LIMIT as _DEFAULT_CYCLE_LIMIT
from ipu_emu.python_model import PythonModel as _PythonModel
from ipu_emu.run_control import RunControl
from ipu_emu.run_status import RunResult, RunState, Stats, Status
from ipu_emu.rust_model import RustModel as _RustModel
from ipu_emu.trace import EMULATOR_VERSION as _EMULATOR_VERSION
from ipu_emu.trace import TraceWriter, read_trace
from ipu_emu.xmem_access import ADDRESS_OPERANDS as _ADDRESS_OPERANDS
from ipu_emu.xmem_access import XmemAccess
from ipu_isa.faults import ArithmeticEvent, FaultId
from ipu_isa.formats import ElementFormat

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
    "EmulatorError",
    "NotYetPortedError",
    "RegisterIndexError",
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
API_VERSION = "2.6.0"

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
        backend: The implementation that runs it (2.4.0): ``"python"`` (the
            emulator, the reference) or ``"rust"`` (the Rust port, which raises
            :class:`~ipu_emu.errors.NotYetPortedError` for what it does not
            implement yet). ``None`` takes ``IPU_EMU_BACKEND``, then the
            build's (``--config=rust``), then ``"python"``
            (``ipu_emu.backend``).

    Raises:
        ConfigurationError: *backend* names no backend, the Rust backend is
            not built, or *fmt* is no element format.
    """

    def __init__(
        self, fmt: ElementFormat = ElementFormat.NX8, *, backend: str | None = None
    ) -> None:
        if resolve_backend(backend) is Backend.RUST:
            self._model: ModelBackend = _RustModel(fmt)
        else:
            self._model = _PythonModel(fmt)

    @property
    def backend(self) -> str:
        """The backend that runs this model, ``"python"`` or ``"rust"`` (2.4.0)."""
        return Backend.RUST.value if isinstance(self._model, _RustModel) else Backend.PYTHON.value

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
        self._model.reset(fmt)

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
        self._model.load_program(words)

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
        self._model.set_fault_enable(fault, enabled)

    def element_format(self) -> ElementFormat:
        """The element format the model runs in (2.3.0): the constructor's,
        or the last :meth:`reset`'s."""
        return self._model.element_format()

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
        return self._model.read_imem(pc)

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
        return self._model.read_register(name, index)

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
        self._model.write_register(name, value, index)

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
        self._model.write_register_bytes(name, offset, data)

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
        self._model.write_pc(pc)

    def read_xmem(self, address: int, size: int) -> bytes:
        """The *size* bytes of XMEM from byte *address*.

        Raises:
            ConfigurationError: *address* or *size* is not an int, or the
                range is outside XMEM.
        """
        return self._model.read_xmem(address, size)

    def write_xmem(self, address: int, data: bytes) -> None:
        """Write XMEM, only while halted.

        Args:
            address: The first byte.
            data: The bytes.

        Raises:
            ConfigurationError: The model is running or faulted, *address* is
                not an int, or the range is outside XMEM.
        """
        self._model.write_xmem(address, data)

    def read_xmem_metadata(self, address: int) -> int:
        """The 16-bit metadata word of the 128-byte XMEM unit at *address*
        (2.0.0, ADR 0007).

        Args:
            address: The unit's first byte, a multiple of 128.

        Returns:
            The word; 0 when it was never written.

        Raises:
            ConfigurationError: *address* is not an int, is outside XMEM or is
                not unit-aligned.
        """
        return self._model.read_xmem_metadata(address)

    def write_xmem_metadata(self, address: int, word: int) -> None:
        """Write the metadata word of the 128-byte XMEM unit at *address*,
        only while halted (2.0.0, ADR 0007). The unit's bytes are unchanged.

        Args:
            address: The unit's first byte, a multiple of 128.
            word: The unsigned 16-bit word.

        Raises:
            ConfigurationError: The model is running or faulted; *address* is
                not an int, outside XMEM or not unit-aligned; *word* is not
                16-bit unsigned.
        """
        self._model.write_xmem_metadata(address, word)

    def observe_xmem_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """Report every XMEM read the program makes (1.4.0): ``callback(address,
        size)`` in bytes, as each word reads. A commit record carries the
        word's writes only; a viewer that shows its reads (the Cycle
        Inspector) takes them from here. Host accesses (:meth:`read_xmem`,
        :meth:`write_xmem`) are not reported. Returns a function that stops
        the reports.

        When the callback is called differs by backend. On the Python
        backend it is called during the step or run, as the word runs. On
        the Rust backend the events are kept and the callback is called when
        the ``step``, ``run`` or ``debug_run`` returns (a long run delivers
        them after each chunk of words, then goes on; a debug run at each
        stop, before its callback): the model has already run on, so state
        read inside the callback is the state then, not the word's. If a
        callback raises, the error propagates from that call, the model has
        already advanced, and the events not yet delivered are dropped. If
        the call itself raised, that error is the one raised, a callback's
        error kept as its context.
        """
        return self._model.observe_xmem_reads(callback)

    def observe_xmem_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """Report every XMEM write (2.3.0): ``callback(address, size)`` in
        bytes, as each is made, the program's and the host's
        (:meth:`write_xmem`) alike. A debugger that shows the row the AaQ
        stage stored last takes it from here. Metadata writes are not
        reported. Returns a function that stops the reports.
        """
        return self._model.observe_xmem_writes(callback)

    def observe_xmem_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        """Report every XMEM row the program reads or writes (2.1.0), with the
        registers that addressed it: ``callback(access)`` with an
        :class:`~ipu_emu.xmem_access.XmemAccess` (the base CR and the offset
        LR, their numbers and values), as each op issues. A word that faults
        (F-6 for a row outside XMEM or its table included) issues no op, so
        its accesses are not reported. Unlike :meth:`observe_xmem_reads`, it
        names the table an access belongs to (its base CR) and the row within
        it (the offset). Host accesses are not reported. ``access.cycle``
        counts the words begun since the callback was attached, from 0; a
        callback attached by another callback sees only later words. Returns
        a function that stops the reports.

        When the callback is called differs by backend. On the Python
        backend it is called during the step or run, as the word runs. On
        the Rust backend the events are kept and the callback is called when
        the ``step``, ``run`` or ``debug_run`` returns (a long run delivers
        them after each chunk of words, then goes on; a debug run at each
        stop, before its callback): the model has already run on, so state
        read inside the callback is the state then, not the word's. If a
        callback raises, the error propagates from that call, the model has
        already advanced, and the events not yet delivered are dropped. If
        the call itself raised, that error is the one raised, a callback's
        error kept as its context.
        """
        return self._model.observe_xmem_accesses(callback)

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
            ConfigurationError: The model is running or faulted, an ID, first
                row or row count is not an int, an ID is not 0-15, a table has
                no rows or reaches outside XMEM.
        """
        self._model.bind_tables(tables)

    def tables(self) -> Mapping[int, tuple[int, int]] | None:
        """The bound table set as :meth:`bind_tables` took it (2.2.0), a copy,
        or ``None`` when none is bound."""
        return self._model.tables()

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
        return self._model.table_row(table_id, offset)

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
            EmulatorError: The word does what the ISA leaves undefined (an
                ``ACC.STRIDE`` past the end of R_ACC). Raised as this class
                itself, not a subclass (2.5.0).
            RegisterIndexError: An operand of the word names no register (an
                ``ACC.RESHAPE`` mask code past the LRs; 2.5.0).
            OverflowError: An ``ACTIVATE.EXACT`` result is outside the FP32
                range; the word leaves XMEM untouched (2.6.0).
        """
        return self._model.step()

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
            EmulatorError: As :meth:`step`.
            RegisterIndexError: As :meth:`step`.
            OverflowError: As :meth:`step`.
        """
        return self._model.run(max_cycles, trace)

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
            OverflowError: As :meth:`step`.
        """
        return self._model.debug_run(
            lambda cycles: callback(self, cycles), break_on_entry, max_cycles, control
        )

    def attach_alias_profile(self, profile: AliasProfile) -> None:
        """Profile the ISA aliases of every later step or run into *profile*
        (1.3.0); only while halted. A profile belongs to one model; attaching
        another profile detaches the one before.

        The model fills the profile, a plain-data result (2.3.0): once each
        :meth:`step`, :meth:`run` or :meth:`debug_run` returns,
        ``profile.to_dict()`` reports every word stepped or run since the
        attachment, and its metadata holds the caller's names with the
        model's ``mode`` and ``dtype``. A backend that measures the aliases
        itself writes the report with ``AliasProfile.fill()`` then; the
        Python backend records into the profile as it runs; the Rust
        backend (2.4.0) fills it with the same report.

        Args:
            profile: A new ``AliasProfile``, or the one attached before.

        Raises:
            ConfigurationError: The model is running or faulted, or at a
                :meth:`debug_run` stop; *profile* is no ``AliasProfile``, was
                filled with ``AliasProfile.fill()``, or already records
                another model.
        """
        self._model.attach_alias_profile(profile)

    def alias_profile(self) -> AliasProfile | None:
        """The profile :meth:`attach_alias_profile` attached, or ``None`` (1.3.0)."""
        return self._model.alias_profile()

    def stats(self) -> Stats:
        """A snapshot of the run statistics (1.1.0): the counters since the
        last :meth:`reset` or :meth:`load_program`."""
        return self._model.stats()

    def fault_enabled(self, fault: FaultId) -> bool:
        """Whether a fault's enable bit is set (IPU-FLT-5; 1.2.0).

        Args:
            fault: The fault.

        Returns:
            True when the bit is set (a modelled fault then halts the IPU).

        Raises:
            ConfigurationError: *fault* is no ``FaultId``.
        """
        return self._model.fault_enabled(fault)

    def fault_flags(self) -> frozenset[FaultId]:
        """The sticky fault flags (1.2.0): every fault that happened since the
        last :meth:`reset`, whether it halted or, with its enable bit clear,
        did not. A run does not clear them."""
        return self._model.fault_flags()

    def arith_flags(self) -> frozenset[ArithmeticEvent]:
        """The sticky arithmetic-event flags (E04-23; 1.2.0) set since the
        last :meth:`reset`."""
        return self._model.arith_flags()

    def trace_header(self) -> dict[str, Any]:
        """The header of a trace of the loaded program (1.2.0), for
        :class:`TraceWriter`: the ``trace.v1.json`` header (schema version,
        ISA digest, element format, program digest and emulator version)."""
        return self._model.trace_header()

    @property
    def status(self) -> Status:
        """The run state, PC and (when faulted) the fault."""
        return self._model.status


def xmem_rows(fmt: ElementFormat) -> int:
    """The XMEM rows a program can address in *fmt* (2.3.0): the first 16384
    in NX8, all of XMEM in FP32; a row past them faults F-6.

    Args:
        fmt: The element format.

    Returns:
        The row count.
    """
    return _XMEM_ADDRESSABLE_ROWS if _is_wide_format(fmt) else _EIGHT_BIT_ROWS
