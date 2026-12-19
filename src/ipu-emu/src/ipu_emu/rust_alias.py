"""The alias profile of the Rust backend (#351): its runs' records, replayed
through the Python profiler.

Rust measures no alias itself. While a profile is attached, each step, run
and debug run keeps its commit records; this module turns every record back
into what the Python cycle shows its observers (``begin``, each op's
``IssueFacts`` at ``issued`` and ``retired``, ``end``) and feeds an
:class:`~ipu_emu.alias_observer.ExecutionObserver` with them. The observer and
the detectors are the Python backend's own, so the measurements have a single
source. The observer records into a private profile; the attached one is
filled with its report (``AliasProfile.fill``) once each step, run or debug
run returns.

A record holds what the observer needs except the registers the word read:
those are the snapshot at the word's start, kept here from the model's
registers when a run starts (or resumes after a stop) and each record's
register writes. Without a profile nothing of this runs, and Rust keeps no
record.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from ipu_emu.alias_observer import ExecutionObserver
from ipu_emu.alias_profile import AliasProfile
from ipu_emu.cycle import IssuedOp, Schedule, schedule_word
from ipu_emu.errors import NotYetPortedError
from ipu_emu.issue import IssueFacts
from ipu_emu.resolver import (
    CR_REG_COUNT,
    LR_REG_COUNT,
    READ_CR,
    READ_LCR,
    READ_LCR_HALF,
    READ_LR,
    READ_OTHER,
    FaithfulResolver,
)
from ipu_isa.codec.word import DecodedWord
from ipu_isa.faults import FaultId
from ipu_isa.formats import ElementFormat
from ipu_isa.geometry import INST_MEM_WORDS

_LRS: int = LR_REG_COUNT
_CRS: int = CR_REG_COUNT

#: The slots whose ops the replay shows the observer: the ported ones (#346).
#: Another slot's facts (a MULT's scalar, an XMEM access) are not in a record.
PROFILED_SLOTS = frozenset({"lr", "cond", "break"})
#: The operand reads the replay resolves from the registers it keeps.
_REPLAYED_READS = frozenset({READ_LR, READ_CR, READ_LCR, READ_LCR_HALF, READ_OTHER})
#: The faults that end a word before it starts: the observer never sees it.
_BEFORE_THE_WORD = frozenset({FaultId.F1.value, FaultId.F2.value, FaultId.F9.value})


def check_profilable(words: Iterable[Mapping[str, int] | None]) -> None:
    """Raise unless the replay profiles every op of *words* (a program's
    IMEM): every op is in :data:`PROFILED_SLOTS` (or a NOP) and reads only
    what the replay resolves.

    Raises:
        NotYetPortedError: An op the Rust backend's alias profile does not
            replay yet; nothing is changed.
    """
    for fields in words:
        if fields is None:
            continue
        schedule = schedule_word(fields)
        ops = [*schedule.slot_ops, *schedule.lr_ops]
        if schedule.break_op is not None:
            ops.append(schedule.break_op)
        for op in ops:
            if not _replayed(op):
                raise NotYetPortedError(f"the alias profile of {op.slot} {op.plan.inst_name}")


def _started(fault: tuple[int, int] | None) -> bool:
    """Whether a word that faulted with *fault* (F-n's n, pc) started.

    F-9, F-2 and F-1 fault before the word starts: the observer never sees
    it. F-3 (the LR conflict) faults after the slots before LR. No other
    fault reaches a profiled program (:func:`check_profilable`).

    Raises:
        NotYetPortedError: Any other fault.
    """
    if fault is None or fault[0] == FaultId.F3.value:
        return True
    if fault[0] in _BEFORE_THE_WORD:
        return False
    raise NotYetPortedError(f"the alias profile of a word that faults F-{fault[0]}")


def _replayed(op: IssuedOp) -> bool:
    """Whether the replay shows the observer *op* as the Python cycle does."""
    plan = op.plan
    if op.operands is None or plan.inst_name == "NOP":
        return True
    return (
        op.slot in PROFILED_SLOTS
        and not plan.is_mult
        and not plan.alias_checks
        and all(read.code in _REPLAYED_READS for read in plan.reads)
    )


#: A native record: (cycle, pc_before, pc_after, ops, reg_writes, outcome,
#: fault, arith_events); a register write is (bank, index, value, None) of a
#: scalar register, (bank, offset, None, data) of a vector one.
NativeRecord = tuple[
    int, int, int, list[Any], list[tuple[str, int, int | None, bytes | None]], str, Any, Any
]


class NativeReads(Protocol):
    """The extension model's reads this module uses."""

    def read_imem(self, pc: int) -> bytes | None: ...

    def read_scalar(self, name: str, index: int) -> int: ...


class _Registers:
    """The LRs and CRs a word reads, as ``resolve_lcr_half`` reads a file."""

    __slots__ = ("cr", "lr")

    def __init__(self, lr: Sequence[int], cr: Sequence[int]) -> None:
        self.lr = list(lr)
        self.cr = list(cr)

    def get_lr(self, index: int) -> int:
        return self.lr[index]

    def get_cr(self, index: int) -> int:
        return self.cr[index]


class _Unobserved:
    """XMEM and the register file as the observer attaches to them: Rust
    reports no access, so nothing is observed."""

    @staticmethod
    def add_observer(callback: object) -> Any:
        return lambda: None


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


class _State:
    """The part of ``IpuState`` the observer reads."""

    def __init__(self, native: NativeReads, fmt: ElementFormat) -> None:
        self.fmt = fmt
        self.xmem = _Unobserved()
        self.regfile = _Unobserved()
        self.inst_mem = _InstMem(native)
        self.program_counter = 0


class _Live:
    """What ``FaithfulResolver`` reads of a state: the live register file,
    set per word."""

    def __init__(self) -> None:
        self.regfile = _Registers([0] * _LRS, [0] * _CRS)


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
        self._state = _State(native, fmt)
        self._observer = ExecutionObserver(recorder, self._state)  # type: ignore[no-untyped-call]
        self._schedules: dict[int, Schedule | None] = {}
        self._registers = _Registers([0] * _LRS, [0] * _CRS)
        self._live = _Live()
        # The Python backend's resolver: the reads a profiled op makes
        # (_REPLAYED_READS) need only the two register files.
        self._resolver = FaithfulResolver(self._live)  # type: ignore[arg-type]

    def forget_program(self) -> None:
        """A program was loaded: decode IMEM afresh."""
        self._state.inst_mem = _InstMem(self._native)
        self._schedules.clear()

    def sync(self) -> None:
        """Read the registers before the model runs: the host may have written them."""
        read = self._native.read_scalar
        self._registers = _Registers(
            [read("lr", i) for i in range(_LRS)], [read("cr", i) for i in range(_CRS)]
        )

    def feed(self, records: Iterable[NativeRecord]) -> None:
        """Show the observer each record's word, as the Python cycle runs it."""
        for record in records:
            self._word(record)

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

    def _word(self, record: NativeRecord) -> None:
        _, pc, pc_after, _, writes, _, fault, _ = record
        if not _started(fault):
            return
        observer = self._observer
        observer.begin(pc)  # type: ignore[no-untyped-call]
        schedule = self._schedule(pc)
        snapshot = self._registers
        live = _Registers(snapshot.lr, snapshot.cr)
        before: Sequence[IssuedOp] = ()
        after: Sequence[IssuedOp] = ()
        written: set[int] = set()
        if schedule is not None:
            before, after = (
                schedule.slot_ops[: schedule.lr_position],
                schedule.slot_ops[schedule.lr_position :],
            )
            for op in before:
                self._op(op, snapshot, live)
            if fault is not None:
                return
            for op in schedule.lr_ops:
                self._op(op, snapshot, live)
                written.update(op.lr_writes)
        # The record's register writes are all the LR sub-slots': the profiled
        # slots write no other register, so the live file the slots after LR
        # read is the snapshot with these writes. Anything else would break
        # that ordering: refuse it rather than replay it wrong.
        for bank, index, value, _ in writes:
            if bank == "lr" and index in written and value is not None:
                live.lr[index] = value
            elif bank in ("lr", "cr"):
                raise NotYetPortedError(f"the alias profile of a write to {bank}{index} at {pc}")
        self._registers = live
        # The slots after LR read the live file: the LR sub-slots' writes.
        for op in after:
            self._op(op, snapshot, live)
        self._state.program_counter = pc_after
        observer.end()  # type: ignore[no-untyped-call]

    def _op(self, op: IssuedOp, snapshot: _Registers, live: _Registers) -> None:
        plan = op.plan
        if op.operands is None or plan.inst_name == "NOP" or op.slot == "break":
            return
        if not _replayed(op):  # check_profilable refused the program
            raise NotYetPortedError(f"the alias profile of {op.slot} {plan.inst_name}")
        self._live.regfile = live
        operands = self._resolver.resolve(plan, op.operands, snapshot)  # type: ignore[arg-type]
        facts = IssueFacts(op.slot, plan, op.operands, operands, None, None, op.lr_writes, None)
        self._observer.issued(facts)
        self._observer.retired(facts, None)
