"""The alias profile of the Rust backend (#351, #350): its runs' records,
replayed through the Python profiler.

Rust measures no alias itself. While a profile is attached, each step, run
and debug run keeps its commit records, and each record carries what each of
its ops did that a record does not otherwise hold: its vector register
writes and its XMEM reads and writes, with their bytes. This module turns
every record back into what the Python cycle shows its observers (``begin``,
each op's ``IssueFacts`` at ``issued`` and ``retired``, its register and
XMEM events in between, ``end``) and feeds an
:class:`~ipu_emu.alias_observer.ExecutionObserver` with them. The observer,
the detectors and the issue step that builds an op's facts
(:func:`ipu_emu.issue.issue_facts`) are the Python backend's own, so the
measurements have a single source. The observer records into a private
profile; the attached one is filled with its report (``AliasProfile.fill``)
once each step, run or debug run returns.

The registers the replay reads are a copy of the model's (a ``RegFile``),
read when a run starts (or resumes after a stop) and kept with each record's
register writes; each word reads it at its start as the cycle reads its
snapshot. A word that raises shows the observer what the Python cycle does
up to the error: the extension keeps its ops' events. The host's register
and XMEM writes and a reset reach the observer as they reach it on the
Python backend (:meth:`RustAliasProfiler.register_written`,
:meth:`~RustAliasProfiler.xmem_written`, :meth:`~RustAliasProfiler.reset`).
Without a profile nothing of this runs, and Rust keeps no record.
"""

from __future__ import annotations

import struct
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

from ipu_emu.alias_observer import ExecutionObserver
from ipu_emu.alias_profile import AliasProfile
from ipu_emu.cycle import IssuedOp, Schedule, schedule_word
from ipu_emu.cycle_view import CycleView
from ipu_emu.issue import IssueFacts, issue_facts
from ipu_emu.numerics.codecs import codec_for
from ipu_emu.regfile import RegFile
from ipu_emu.resolver import FaithfulResolver
from ipu_emu.xmem import XMEM_SIZE_BYTES
from ipu_isa.codec.word import DecodedWord
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import INST_MEM_WORDS
from ipu_isa.slots import Slot

#: The slots whose ops the replay shows the observer: every slot (#350).
PROFILED_SLOTS = frozenset(slot.value for slot in Slot)
#: The faults that end a word before it starts: the observer never sees it.
_BEFORE_THE_WORD = frozenset({FaultId.F1.value, FaultId.F2.value, FaultId.F9.value})

#: An op's trace in a native record: (slot, its vector writes as (bank,
#: start, end), its XMEM traffic as (write, address, data)).
_OpTrace = tuple[str, list[tuple[str, int, int]], list[tuple[bool, int, bytes]]]
#: A native record: (cycle, pc_before, pc_after, ops, reg_writes, outcome,
#: fault, arith_events, xmem_writes, xmem_meta_writes, op traces); a register
#: write is (bank, index, value, None) of a scalar register, (bank, offset,
#: None, data) of a vector one (``ipu_emu.rust_records``).
NativeRecord = tuple[
    int,
    int,
    int,
    list[Any],
    list[tuple[str, int, int | None, bytes | None]],
    str,
    Any,
    Any,
    Any,
    Any,
    list[_OpTrace] | None,
]
#: A Python observer of the state's XMEM or register file.
_Callback = Callable[..., None]


class NativeReads(Protocol):
    """The extension model's reads this module uses."""

    def read_imem(self, pc: int) -> bytes | None: ...

    def read_scalar(self, name: str, index: int) -> int: ...

    def read_vector(self, name: str, index: int) -> bytes: ...

    def read_xmem(self, address: int, size: int) -> bytes: ...

    def take_error_trace(self) -> tuple[int, list[_OpTrace], bool] | None: ...


class _Hook:
    """XMEM or the register file as the observer attaches to it: the replay
    calls the observer's callback itself, with what Python's would hear."""

    def __init__(self) -> None:
        self.callback: _Callback = lambda *args: None

    def add_observer(self, callback: _Callback) -> Callable[[], None]:
        self.callback = callback

        def detach() -> None:
            self.callback = lambda *args: None

        return detach


class _Xmem(_Hook):
    """XMEM as the observer reads it: the model's."""

    def __init__(self, native: NativeReads) -> None:
        super().__init__()
        self._native = native

    def snapshot_bytes(self, address: int, size: int) -> bytes:
        return self._native.read_xmem(address, size)


class _InstMem:
    """IMEM as the observer reads it (``state.inst_mem``): each entry's
    fields, or ``None``."""

    def __init__(self, native: NativeReads) -> None:
        self._native = native
        self._words: dict[int, Mapping[str, int] | None] = {}

    def __len__(self) -> int:
        return INST_MEM_WORDS

    def __getitem__(self, pc: int) -> Mapping[str, int] | None:
        if pc not in self._words:
            raw = self._native.read_imem(pc) if 0 <= pc < INST_MEM_WORDS else None
            self._words[pc] = (
                None if raw is None else DecodedWord.from_word(int.from_bytes(raw, "little"))
            )
        return self._words[pc]


class _Stats:
    """The statistics an op's issue counts in: the replay's are thrown away
    (Rust counts its own)."""

    def __init__(self) -> None:
        self.mult_identity_cycles = 0
        self.alias_hits: Counter[str] = Counter()


class _State:
    """The part of ``IpuState`` the observer, the resolver and the issue step
    read: ``regfile`` is the live copy of the model's registers."""

    def __init__(self, native: NativeReads, fmt: ElementFormat) -> None:
        self.fmt = fmt
        self.codec = codec_for(fmt)
        self.xmem = _Xmem(native)
        self.regfile: Any = _Hook()
        self.inst_mem = _InstMem(native)
        self.program_counter = 0
        self.stats = _Stats()


class _Engine:
    """The part of ``Ipu`` the issue step reads, and the cycle whose snapshot
    the observer's operand windows read (its ``cycle_source``)."""

    def __init__(self, state: _State) -> None:
        self.state = state
        self.view = CycleView(state)  # type: ignore[arg-type]
        self.snapshot = RegFile()
        self.view.snapshot = self.snapshot

    @property
    def codec(self) -> Any:
        return self.state.codec


class RustBridge:
    """An attached profile's ``observer`` on the Rust backend: like the Python
    backend's, it names the model the profile belongs to (``state``, while
    that model lives), and the profile refuses ``fill()`` from anyone else."""

    def __init__(self, model: object) -> None:
        self._model = weakref.ref(model)

    @property
    def state(self) -> object | None:
        return self._model()

    def detach(self) -> None:
        """Nothing to stop observing: the model feeds the profiler."""


def _visible(schedule: Schedule) -> list[IssuedOp]:
    """The ops of *schedule* the observer hears of, in the order they run:
    the LR sub-slots, then the slots after them (never BREAK, never a NOP)."""
    ops = [*schedule.lr_ops, *schedule.slot_ops[schedule.lr_position :]]
    return [op for op in ops if op.operands is not None and op.plan.inst_name != "NOP"]


class RustAliasProfiler:
    """The Python profiler, fed with a Rust model's records.

    Args:
        profile: The attached profile, filled by :meth:`fill`.
        native: The extension model the records come from.
        fmt: The model's element format (the report's ``mode`` and ``dtype``).
        owner: The model the profile now belongs to.
    """

    def __init__(
        self, profile: AliasProfile, native: NativeReads, fmt: ElementFormat, owner: object
    ) -> None:
        self.profile = profile
        self._bridge = RustBridge(owner)
        profile.bind_backend(self._bridge)
        self._native = native
        recorder = AliasProfile.with_registry(profile.registry, examples=profile.example_limit)
        # One metadata dict, as on Python: the observer adds mode and dtype to
        # the attached profile's, and the report reads the caller's later edits.
        recorder.metadata = profile.metadata
        self._recorder = recorder
        state = _State(native, fmt)
        self._state = state
        observer = ExecutionObserver(recorder, state)  # type: ignore[no-untyped-call]
        self._observer = observer
        self._memory = state.xmem
        self._registers = state.regfile
        state.regfile = RegFile()
        self._engine = _Engine(state)
        observer.cycle_source = lambda: self._engine  # type: ignore[assignment]
        self._resolver = FaithfulResolver(state)  # type: ignore[arg-type]
        self._schedules: dict[int, Schedule | None] = {}

    def forget_program(self) -> None:
        """A program was loaded: decode IMEM afresh."""
        self._state.inst_mem = _InstMem(self._native)
        self._schedules.clear()

    def sync(self) -> None:
        """Read the registers before the model runs: the host may have written them."""
        live = self._state.regfile
        for desc in live.schema:
            size = desc.size_bytes
            for index in range(desc.count):
                if desc.is_vector:
                    data = bytes(self._native.read_vector(desc.name, index))
                else:
                    data = struct.pack("<I", self._native.read_scalar(desc.name, index))
                live.mutable(desc.name, index * size, size)[:] = data

    def reset(self, fmt: ElementFormat) -> None:
        """The model was reset to *fmt*: what ``IpuState.reset`` tells the
        observer (every register written, XMEM cleared)."""
        self._state.fmt = fmt
        self._state.codec = codec_for(fmt)
        for desc in self._state.regfile.schema:
            self._registers.callback(desc.name, 0, desc.size_bytes * desc.count)
        self._memory.callback("clear", 0, XMEM_SIZE_BYTES, None)

    def register_written(self, name: str, offset: int, size: int) -> None:
        """The host wrote *size* bytes of register *name* from byte *offset*."""
        canonical = self._state.regfile.descriptor(name).name
        self._registers.callback(canonical, offset, size)

    def xmem_written(self, address: int, data: bytes) -> None:
        """The host wrote *data* at XMEM byte *address*."""
        self._memory.callback("write", address, len(data), data)

    def feed(self, records: Iterable[NativeRecord]) -> None:
        """Show the observer each record's word, as the Python cycle runs it."""
        for record in records:
            self._word(record)

    def feed_error(self) -> None:
        """Show the observer the word that raised out of the last call into
        the model, if one did: as far as the Python cycle got."""
        trace = self._native.take_error_trace()
        if trace is None:
            return
        pc, traces, in_check = trace
        schedule = self._begin(pc)
        if schedule is None:
            return
        ops = _visible(schedule)
        if in_check:  # the LR sub-slots ran, then the check phase raised
            ops = [op for op in ops if op.slot == "lr"]
        native = self._native
        lr = {
            index: native.read_scalar("lr", index)
            for op in schedule.lr_ops
            for index in op.lr_writes
        }
        self._replay(pc, ops, traces, lr, retire_last=in_check)

    def detach(self) -> None:
        """The model attached another profile: this one keeps its report."""
        if self.profile.observer is self._bridge:
            self.profile.detach()

    def fill(self) -> None:
        """Fill the attached profile with everything recorded since it was
        attached (``AliasProfile.fill``, which only the model may call)."""
        profile = self.profile
        if profile.observer is not self._bridge:
            return  # detached
        profile.fill_as(self._bridge, self._recorder.to_dict())

    def _schedule(self, pc: int) -> Schedule | None:
        if pc not in self._schedules:
            fields = self._state.inst_mem[pc]
            self._schedules[pc] = None if fields is None else schedule_word(fields)
        return self._schedules[pc]

    def _begin(self, pc: int) -> Schedule | None:
        """Start the word at *pc*: its snapshot, the observer's ``begin``."""
        self._state.regfile.copy_into(self._engine.snapshot)
        self._observer.begin(pc)  # type: ignore[no-untyped-call]
        return self._schedule(pc)

    def _word(self, record: NativeRecord) -> None:
        _, pc, pc_after, _, writes, _, fault, _, _, _, traces = record
        if fault is not None and fault[0] in _BEFORE_THE_WORD:
            return
        schedule = self._begin(pc)
        if fault is not None and fault[0] == FaultId.F3.value:
            return  # before any op
        lr = {i: v for bank, i, v, _ in writes if bank == "lr" and v is not None}
        if schedule is not None:
            ops = _visible(schedule)
            if fault is not None:
                # A check fault: the LR sub-slots ran, then the word faulted.
                ops = [op for op in ops if op.slot == "lr"]
                self._replay(pc, ops, [(op.slot, [], []) for op in ops], {}, retire_last=True)
                return
            self._replay(pc, ops, traces or [], lr, retire_last=True)
        live = self._state.regfile
        for bank, at, value, data in writes:
            if data is not None:
                live.mutable(bank, at, len(data))[:] = data
            elif value is not None:
                live.mutable(bank, at * 4, 4)[:] = struct.pack("<I", value)
        self._state.program_counter = pc_after
        self._observer.end()  # type: ignore[no-untyped-call]

    def _replay(
        self,
        pc: int,
        ops: Sequence[IssuedOp],
        traces: Sequence[_OpTrace],
        lr: Mapping[int, int],
        *,
        retire_last: bool,
    ) -> None:
        """Show the observer *ops* with what *traces* says each did, the last
        one retired only when *retire_last*. *lr* holds the values the LR
        sub-slots wrote, which the ops after them read."""
        if len(traces) > len(ops) or (retire_last and len(traces) != len(ops)):
            raise ValueError(f"the Rust model traced {len(traces)} ops of the word at {pc}")
        inst = self._state.inst_mem[pc] or {}
        snapshot = self._engine.snapshot
        # The LR sub-slots all read before any of them writes.
        lr_ops = [op for op in ops if op.slot == "lr"]
        facts = [self._issue(op, inst, snapshot) for op in lr_ops]
        observer = self._observer
        for index, trace in enumerate(traces):
            op = ops[index]
            if trace[0] != op.slot:
                raise ValueError(f"the Rust model traced {trace[0]} for {op.slot} at {pc}")
            if index == len(lr_ops):
                live = self._state.regfile
                for at, value in lr.items():
                    live.mutable("lr", at * 4, 4)[:] = struct.pack("<I", value)
            issued = facts[index] if index < len(lr_ops) else self._issue(op, inst, snapshot)
            observer.issued(issued)
            self._events(trace)
            if retire_last or index + 1 < len(traces):
                observer.retired(issued, None)

    def _issue(self, op: IssuedOp, inst: Mapping[str, int], snapshot: RegFile) -> IssueFacts:
        """*op*'s facts, as the Python issue step makes them now."""
        plan = op.plan
        self._engine.view.plan = plan
        operands = (
            self._resolver.resolve(plan, op.operands, snapshot)  # type: ignore[arg-type]
            if plan.reads
            else dict(op.operands or {})
        )
        return issue_facts(self._engine, op, inst, operands)  # type: ignore[arg-type]

    def _events(self, trace: _OpTrace) -> None:
        """An op's register and XMEM events, as its Python handler makes them."""
        _, vector_writes, traffic = trace
        memory = self._memory.callback
        for write, address, data in traffic:
            memory("write" if write else "read", address, len(data), bytes(data))
        registers = self._registers.callback
        for bank, start, end in vector_writes:
            registers(bank, start, end - start)
