"""Each step's tables on the Cache Unit's banks: which buffers stay resident.

The hardware XMEM is a cache in front of DRAM (``docs/content/specs/
cache-unit.md``): 16 banks of 1024 rows in every format (FP32, the emulator's
debug mode, takes one row an element), each tensor a *table* (a 4-bit ID in
its CR) whose rows the Cache Unit streams in or keeps whole. A kernel declares
how it walks each table (``[tables]``: ``repetitions``, ``jump_back``,
``overhead_rows``, ``whole_run``; :mod:`ipu_harness.tables`; a multi-stage
kernel's table takes its widest walk over the stages). The emulator's flat
XMEM stands for DRAM: :mod:`ipu_compiler.allocate` gives every buffer its rows
there; this module budgets the banks.

A table's banks, at least (:meth:`Hardware.window`):

* a ``scratch_pad``, a ``whole_run`` table, or one with no declaration: whole;
* a streamed table (read, or written out): the banks its ``jump_back`` reaches
  plus :attr:`Hardware.prefetch_banks` (``jump_back`` 0: 2 banks; 500: 3;
  3000: 4, under the decided rule);
* with :attr:`Hardware.prefetch_next`, the first bank of each table the next
  step streams in, fetched while this step runs.

A buffer one step writes and later steps read in place is *resident* (kept
whole in its banks, under one table ID, from its writer to its last reader: no
DRAM traffic) or *spilled* (streamed out to DRAM and back in). :func:`bank_scan`
decides by a linear scan over the steps (Poletto and Sarkar's linear-scan
register allocation, buffers for registers and banks for the register file):
every hand-over starts resident; at a step over its banks or its table IDs,
the live resident buffer whose next use is furthest, times its banks, is
spilled, until the step fits. A spill a later one made needless is undone at
the end (the latest first). Spilled, a buffer costs its writer a table and
each reader's predecessor a prefetch bank, so the scan goes back to its writer
and checks the steps from there again. A step that fits but for its prefetch
runs without (part of) it: the next step's first fetch then waits
(``StepTables.unfetched``). One that does not fit even so, every buffer
spilled, is an error (``StepTables.errors``): its smallest windows exceed the
banks, and only tiling (later) can run it.

A *cache* (:attr:`ipu_compiler.units.Plan.persistent`: a KV cache) is
written in one call and read in the next. Its home is its DRAM rows, the same
in every call (:mod:`ipu_compiler.allocate`); the host never moves it. In the
banks it is one of two things:

* *streamed*: a table of the steps that use it only, like a spilled
  hand-over. The step that appends to it reads and writes it in one table:
  its window, and one bank more, still draining (:attr:`Hardware.drain_banks`).
  Whole banks drain, so all its rows are read and written though the append
  changes a lane or a few of each (``cache-unit.md`` has no table type that is both
  filled and drained: an assumption the report flags);
* *held*: whole in its banks at every step, and from one call's end into the
  next, under one table ID: no DRAM traffic.

The rule: all are streamed first. Then, the most DRAM rows moved per bank
first, each is held if the scan run again with it held is better: fewer steps
that do not fit, then fewer banks of prefetch given up, then fewer DRAM rows
a call over all the tables. So a cache is held only where the hand-overs it
pushes out cost less than it saves.

A table starts at its buffer's first bank: a step reads a buffer in place
from its first row only (lowering makes a read past it a host copy).

A streamed table is fetched whole at each repetition (an output: drained whole),
and a wider window has
fewer (:attr:`~ipu_harness.manifest.TableDecl.wider`: a convolution's three
image rows kept, the image is read once; one bank less, once an output pixel).
So a table's DRAM rows follow from its banks (:func:`_loads`). The scan starts
every table at its smallest window; then spare banks go to the tables that
re-read most, most DRAM rows saved per bank first (:func:`_upgrade`), and a
table still re-read gets a wider window from the start where the scan run again
moves fewer rows over all the tables and spills nothing more (:func:`_widen`). The open questions are fields of :class:`Hardware`; the report prints
the values it assumed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from ipu_compiler.units import Choice, Plan, Step
from ipu_harness.manifest import TableDecl
from ipu_harness.packing import stored_rows
from ipu_harness.params import CasePlan
from ipu_harness.table_ids import MAX_TABLES
from ipu_harness.tables import declared, declares_tables, stage_names

__all__ = ["Hardware", "StepTables", "Table", "bank_scan", "held_caches", "in_place_of", "kept_ids"]


@dataclass(frozen=True)
class Hardware:
    """The hardware the mapping assumes; each open question a field.

    Attributes:
        banks: XMEM banks (cache-unit.md: 16).
        bank_rows: Rows in a bank (1024).
        max_tables: Table IDs a program has (4 bits: 16).
        prefetch_banks: Banks a streamed table adds so the DMA fetches ahead.
        drain_banks: Banks a table streamed in and out at once (a cache a step
            appends to) adds: the last one left, not yet written to DRAM.
        reach: The banks a ``jump_back`` keeps active: ``"decided"`` (the
            default: 1 with none, else ``max(2, ceil(jump_back / bank_rows))``)
            or ``"strict"`` (``1 + ceil(jump_back / bank_rows)``: the worst
            alignment). Open: the hardware team's answer.
        handover: A buffer may stay in its banks for a later kernel (resident);
            without it every hand-over goes through DRAM.
        prefetch_next: The next step's streamed inputs' first banks count in
            this step (fetched while it runs).
        imem_words: Instruction words a context holds (1024; OQ-4: 128?).
        row_bytes: Bytes a row takes in DRAM (NX8: 128 elements and the 16-bit
            metadata word, ``cache-unit.md``; FP32 is emulator-only).
        dram_gbs: DRAM rate in GB/s, reads and writes together (four HBM4
            channels of 64 GB/s: the IPU paper's platform. An assumption: no
            spec gives the DMA's rate).
        clock_ghz: The IPU's clock (the paper's design point).
    """

    banks: int = 16
    bank_rows: int = 1024
    max_tables: int = 16
    prefetch_banks: int = 1
    drain_banks: int = 1
    reach: Literal["decided", "strict"] = "decided"
    handover: bool = True
    prefetch_next: bool = True
    imem_words: int = 1024
    row_bytes: int = 130
    dram_gbs: float = 256.0
    clock_ghz: float = 1.5

    def __post_init__(self) -> None:
        for name in ("dram_gbs", "clock_ghz"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be a positive number, not {getattr(self, name)}")

    @property
    def dram_rate(self) -> float:
        """DRAM bytes a cycle."""
        return self.dram_gbs / self.clock_ghz

    def window(self, jump_back: int) -> int:
        """The banks a table streamed with ``jump_back`` takes."""
        back = math.ceil(max(0, jump_back) / self.bank_rows)
        if self.reach == "strict":
            active = 1 + back
        else:
            active = 1 if back == 0 else max(2, back)
        return active + self.prefetch_banks

    def whole(self, rows: int) -> int:
        """The banks ``rows`` rows take kept whole."""
        return max(1, math.ceil(rows / self.bank_rows))

    def describe(self) -> list[str]:
        return [
            f"{self.banks} banks x {self.bank_rows} rows, {self.max_tables} table IDs a program",
            f"a streamed table: the banks its jump_back reaches ({self.reach} rule) "
            f"+ {self.prefetch_banks} prefetch",
            "a hand-over stays resident in its banks unless the linear scan spills it"
            if self.handover
            else "every hand-over goes through DRAM (no resident buffers)",
            f"the next step's first banks prefetched: {'yes' if self.prefetch_next else 'no'}",
            f"IMEM {self.imem_words} words a context (OQ-4)",
            f"DRAM rows of {self.row_bytes} B (NX8), {self.dram_gbs:g} GB/s at {self.clock_ghz:g} GHz: "
            f"{self.dram_rate:.0f} B a cycle",
        ]


@dataclass
class Table:
    """One table of one step.

    Attributes:
        buffer: The buffer it reads or writes in place (``None``: a region of
            the step's own, or a value the host writes).
        resident: Its buffer is resident: its banks count in ``held_banks``.
        same_as: Another table of the step reading the same buffer (one
            table under two CRs): that one takes the rows of both and the
            widest walk; this one takes no banks or ID of its own.
        wider: Its other windows, ``(jump_back, repetitions)``, wider each.
        floor: Banks the scan gives it at least (:func:`_widen`).
        loads: Times its rows are fetched, or an output's drained, with the banks it has.
    """

    tensor: str
    cr: str
    kind: str  # read_only / write_only / read_write (a cache appended to) / scratch_pad
    rows: int
    overhead_rows: int
    repetitions: int | None
    jump_back: int | None
    whole_run: bool
    source: str  # the edge kind, or "output" / "scratch"
    buffer: str | None = None
    banks: int = 0
    whole: bool = False
    resident: bool = False
    same_as: str | None = None
    wider: tuple[tuple[int, int], ...] = ()
    floor: int = 0
    loads: int = 1
    dram_reads: int = 0
    dram_writes: int = 0


@dataclass
class StepTables:
    """The tables of one step and its bank budget.

    Attributes:
        position: The step's index in ``Plan.units``.
        held_banks: Banks of the resident buffers live at this step (its own
            resident tables among them).
        held_ids: Table IDs those buffers hold that none of this step's
            tables is.
        prefetch: Banks of the next step's first fetches.
        unfetched: Banks of them that do not fit: those fetches wait for the
            next step.
        errors: Why the step does not fit (the allocation fails).
        findings: What the report flags (the errors among them).
    """

    step: Step
    position: int
    tables: list[Table]
    held_banks: int = 0
    held_ids: int = 0
    prefetch: int = 0
    unfetched: int = 0
    words: int = 0
    emulator_only: tuple[str, ...] = ()
    errors: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)

    @property
    def banks(self) -> int:
        own = sum(t.banks for t in self.tables if not t.resident)
        return own + self.held_banks + self.prefetch

    @property
    def ids(self) -> int:
        return sum(1 for t in self.tables if t.same_as is None) + self.held_ids

    @property
    def dram_reads(self) -> int:
        return sum(t.dram_reads for t in self.tables)

    @property
    def dram_writes(self) -> int:
        return sum(t.dram_writes for t in self.tables)


@dataclass(frozen=True)
class _Buffer:
    """A hand-over that may stay resident: written at ``born``, read in place
    at ``uses`` (unit positions), ``banks`` kept whole."""

    born: int
    uses: tuple[int, ...]
    banks: int

    def live(self, at: int) -> bool:
        return self.born <= at <= self.uses[-1]

    def next_use(self, at: int) -> int:
        return next((u for u in self.uses if u >= at), self.uses[-1])


def _declared(case: CasePlan) -> Mapping[str, TableDecl]:
    """A case's table declarations; a multi-stage kernel's widest over its
    stages, fetched again in each."""
    if not declares_tables(case.manifest):
        return {}
    stages = stage_names(case.manifest)
    if not stages:
        return declared(case)
    return _widest_of((declared(case, stage) for stage in stages), again=True)


def _widest_of(
    walks: Iterable[Mapping[str, TableDecl]], *, again: bool = False
) -> Mapping[str, TableDecl]:
    """Each table's widest walk over ``walks``: one of them runs, or (``again``)
    all do, in turn, and their repetitions add up."""
    out: dict[str, TableDecl] = {}
    for walk in walks:
        for name, d in walk.items():
            had = out.get(name)
            out[name] = d if had is None else _widest(had, d, again=again)
    return out


def _widest(a: TableDecl, b: TableDecl, *, again: bool) -> TableDecl:
    windows = _windows_of_both(_windows(a), _windows(b), again=again)
    return replace(
        a,
        repetitions=windows[0][1],
        jump_back=windows[0][0],
        wider=windows[1:],
        overhead_rows=max(int(a.overhead_rows), int(b.overhead_rows)),
        whole_run=a.whole_run or b.whole_run,
    )


Windows = tuple[tuple[int, int], ...]


def _windows(t: TableDecl | Table) -> Windows:
    """Every ``(jump_back, repetitions)`` the table can be walked with, the smallest first."""
    return ((int(t.jump_back or 0), int(t.repetitions or 1)), *t.wider)


def _windows_of_both(a: Windows, b: Windows, *, again: bool) -> Windows:
    """The windows that serve two walks of one table (:func:`_widest_of`'s ``again``)."""
    out: list[tuple[int, int]] = []
    for back in sorted({back for back, _ in a + b if back >= max(a[0][0], b[0][0])}):
        x, y = (min(n for reach, n in w if reach <= back) for w in (a, b))
        repetitions = x + y if again else max(x, y)
        if not out or repetitions < out[-1][1]:
            out.append((back, repetitions))
    return tuple(out)


def _tables(step: Step, plan: Plan) -> list[Table]:
    """The tables of ``step``, each with its buffer when it is one's rows."""
    edges = {e.tensor: e for e in step.inputs}
    out = _case_tables(step.spans)
    for t in out:
        edge = edges.get(t.tensor)
        if edge is not None:
            t.source = edge.kind
        if edge is not None and edge.kind == "resident" and edge.value in plan.placed:
            t.buffer = plan.placed[edge.value].buffer
        elif t.tensor in step.outputs:
            t.buffer = step.outputs[t.tensor].buffer
            if t.buffer in plan.persistent:
                t.kind, t.source = "read_write", "in place"
    _share(out)
    return out


def _case_tables(cases: Sequence[CasePlan]) -> list[Table]:
    """The tables a kernel uses, in no plan yet: the widest walk of ``cases``
    (one case, or one at each position the kernel may be given). A scratch
    region a declaring kernel leaves out is one it does not touch (a softcap's
    rows without a softcap; a kernel's test fails on one it does)."""
    case, manifest = cases[0], cases[0].manifest
    decls = _widest_of(_declared(c) for c in cases)
    out: list[Table] = []
    for name, tensor in manifest.tensors.items():
        if name not in case.shapes or name not in manifest.abi:
            continue
        d, role = decls.get(name), tensor.role
        if decls and d is None and role == "scratch":  # these cases never touch it: no table
            continue
        out.append(
            Table(
                name,
                str(manifest.abi[name]).upper(),
                {"input": "read_only", "output": "write_only"}.get(role, "scratch_pad"),
                stored_rows(tensor, case),
                int(d.overhead_rows) if d else 0,
                int(d.repetitions) if d else None,
                int(d.jump_back) if d else None,
                bool(d.whole_run) if d else False,
                "output" if role == "output" else "scratch",
                wider=d.wider if d else (),
            )
        )
    return out


def own_banks(case: CasePlan, hw: Hardware) -> int:
    """The fewest banks ``case``'s kernel runs in, nothing else resident."""
    return sum(_min_banks(t, hw)[0] for t in _case_tables([case]))


def _share(tables: list[Table]) -> None:
    """Make reads of one buffer one table (``conv(y) + y``, or ``x`` and ``r``
    two prefixes of it: every table starts at the buffer's first row): the
    first takes the rows of all and the widest walk; the others are
    ``same_as`` it."""
    leaders: dict[str, Table] = {}
    for t in tables:
        if t.buffer is None or t.kind != "read_only":
            continue
        leader = leaders.setdefault(t.buffer, t)
        if leader is t:
            continue
        leader.rows = max(leader.rows, t.rows)
        leader.overhead_rows = max(leader.overhead_rows, t.overhead_rows)
        if leader.repetitions is None or t.repetitions is None:  # one undeclared: kept whole
            leader.repetitions, leader.jump_back, leader.wider = None, None, ()
        else:
            windows = _windows_of_both(_windows(leader), _windows(t), again=False)
            (leader.jump_back, leader.repetitions), leader.wider = windows[0], windows[1:]
        leader.whole_run = leader.whole_run or t.whole_run
        t.same_as = leader.tensor


def _min_banks(t: Table, hw: Hardware) -> tuple[int, bool]:
    """The fewest banks ``t`` takes, and whether those hold all of it."""
    whole = hw.whole(t.rows + t.overhead_rows)
    if t.kind == "scratch_pad" or t.whole_run or t.repetitions is None:
        return whole, True
    window = max(t.floor, _window_banks(t, t.jump_back or 0, hw))
    return min(whole, window), window >= whole


def _window_banks(t: Table, jump_back: int, hw: Hardware) -> int:
    """The banks ``t`` streams through with a window of ``jump_back``."""
    return hw.window(jump_back) + (hw.drain_banks if t.kind == "read_write" else 0)


def _loads(t: Table, banks: int, hw: Hardware) -> int:
    """The times ``t``'s rows cross to DRAM or back with ``banks`` banks: once kept whole,
    else the repetitions of the widest window they hold."""
    if t.kind == "scratch_pad" or t.whole_run or t.repetitions is None:
        return 1
    if banks >= hw.whole(t.rows + t.overhead_rows):
        return 1
    held = [n for back, n in _windows(t) if _window_banks(t, back, hw) <= banks]
    return min(held, default=t.repetitions)


def _more_banks(t: Table, hw: Hardware) -> list[tuple[int, int]]:
    """``(banks, DRAM rows saved)`` of each larger share of the banks that has
    ``t`` fetched, or drained, less often; none for a table walked once."""
    if t.kind == "scratch_pad" or t.resident or t.same_as is not None:
        return []
    now = _loads(t, t.banks, hw)
    whole = hw.whole(t.rows + t.overhead_rows)
    shares = {whole} | {_window_banks(t, back, hw) for back, _ in t.wider}
    ways = 2 if t.kind == "read_write" else 1
    saved = {b: t.rows * (now - _loads(t, b, hw)) * ways for b in shares if t.banks < b <= whole}
    return [(b, s) for b, s in sorted(saved.items()) if s > 0]


def in_place_of(st: StepTables, choice: Choice, hw: Hardware) -> StepTables:
    """``st`` with ``choice`` running it, every other step as it is: a value
    ``st`` finds, or leaves, in its banks stays there, and ``choice``'s own
    tables share what the hand-overs and the next step's prefetch leave (or, if
    that moves fewer rows, the prefetch banks too, each at the rows it holds)."""
    runs = next(c for c in st.step.choices if c.chosen)
    mine = {t.tensor: t for t in st.tables}
    bound = {
        b.value: mine[b.tensor]
        for b in (*runs.match.inputs, *runs.match.outputs)
        if b.value is not None and b.tensor in mine
    }
    values = {b.tensor: b.value for b in (*choice.match.inputs, *choice.match.outputs)}

    def budget(prefetch: int) -> StepTables:
        tables = _case_tables(choice.spans)
        for t in tables:
            value = values.get(t.tensor)
            same = None if value is None else bound.get(value)
            if same is not None:
                t.buffer, t.source, t.resident = same.buffer, same.source, same.resident
                t.kind = "read_write" if same.kind == "read_write" else t.kind
        _share(tables)
        for t in tables:
            if t.same_as is not None or t.resident:
                t.banks, t.whole = 0, True
            else:
                t.banks, t.whole = _min_banks(t, hw)
        out = replace(st, tables=tables, prefetch=prefetch, unfetched=st.unfetched, findings=[])
        out.unfetched += st.prefetch - prefetch
        _drop_prefetch(out, hw)
        _upgrade(out, hw)
        for t in tables:
            _traffic(t, hw)
        out.errors = _errors(out, hw)
        return out

    return min(
        (budget(p) for p in sorted({st.prefetch, 0}, reverse=True)),
        key=lambda s: (
            bool(s.errors),
            s.dram_reads + s.dram_writes + s.unfetched * hw.bank_rows,
        ),
    )


def _candidates(plan: Plan, tables: Mapping[int, list[Table]], hw: Hardware) -> dict[str, _Buffer]:
    """The buffers that may stay resident: written by a step, read in place by
    later steps and by nothing else (no graph result, no host reader), and no
    larger than all the banks."""
    born: dict[str, int] = {}
    uses: dict[str, list[int]] = {}
    span: dict[str, int] = {}
    position = plan.positions()
    for step in plan.steps:
        here = position[step.index]
        for t in tables[step.index]:
            if t.buffer is None:
                continue
            end = t.rows + t.overhead_rows
            span[t.buffer] = max(span.get(t.buffer, 0), end)
            if t.kind == "write_only":
                born.setdefault(t.buffer, here)
            else:
                uses.setdefault(t.buffer, []).append(here)
    elsewhere = {
        plan.placed[e.value].buffer
        for u in plan.units
        for e in getattr(u, "inputs", ())
        if e.kind != "resident" and e.value in plan.placed
    }
    elsewhere |= {plan.placed[o].buffer for o in plan.graph.results if o in plan.placed}
    out = {}
    for buffer, first in born.items():
        later = sorted(u for u in uses.get(buffer, ()) if u > first)
        if not later or buffer in elsewhere or buffer in plan.persistent:
            continue
        banks = hw.whole(max(span[buffer], plan.buffers.get(buffer, 0)))
        if banks <= hw.banks:
            out[buffer] = _Buffer(first, tuple(later), banks)
    return out


def _cost(
    st: StepTables,
    following: list[Table] | None,
    resident: set[str],
    buffers: Mapping[str, _Buffer],
    hw: Hardware,
) -> None:
    """Set ``st``'s banks and IDs, ``resident`` the resident buffers."""
    touched = set()
    for t in st.tables:
        t.resident = t.buffer in resident
        if t.resident:
            touched.add(t.buffer)
        if t.same_as is not None:
            t.banks, t.whole = 0, True
        elif t.resident:
            assert t.buffer is not None  # resident: ``t.buffer in resident``
            t.banks, t.whole = buffers[t.buffer].banks, True
        else:
            t.banks, t.whole = _min_banks(t, hw)
    live = [b for b in resident if buffers[b].live(st.position)]
    st.held_banks = sum(buffers[b].banks for b in live)
    st.held_ids = sum(1 for b in live if b not in touched)
    st.prefetch = 0
    if hw.prefetch_next and following:
        first: dict[object, int] = {}  # one prefetch a buffer (a value the host writes: its own)
        for t in following:
            streamed_in = t.kind in ("read_only", "read_write")
            if streamed_in and t.same_as is None and t.buffer not in resident:
                key = t.buffer if t.buffer is not None else id(t)
                first[key] = max(first.get(key, 0), min(hw.prefetch_banks, _min_banks(t, hw)[0]))
        st.prefetch = sum(first.values())


def bank_scan(plan: Plan, hw: Hardware | None = None) -> list[StepTables]:
    """Every step's tables and banks, the hand-overs resident or spilled by a
    linear scan (see the module docstring). A step that cannot fit has
    ``errors``; DRAM traffic is set; nothing is assembled."""
    hw = hw or Hardware()
    tables = {s.index: _tables(s, plan) for s in plan.steps}
    buffers = _candidates(plan, tables, hw)
    out = _scan(plan, tables, buffers, frozenset(), hw)
    if not plan.persistent or not hw.handover:
        return _widen(out, lambda: _scan(plan, tables, buffers, frozenset(), hw), hw)
    caches = _caches(plan, tables, hw)
    moved = dict.fromkeys(caches, 0)
    for t in (t for st in out for t in st.tables):
        if t.buffer in moved:
            moved[t.buffer] += t.dram_reads + t.dram_writes
    held: frozenset[str] = frozenset()
    best = _burden(out)
    for cache in sorted(caches, key=lambda c: -moved[c] / caches[c].banks):
        if sum(caches[c].banks for c in {*held, cache}) >= hw.banks:
            continue  # no bank left for any step's own tables
        trial = held | {cache}
        found = _burden(_scan(plan, tables, buffers | caches, trial, hw))
        if found < best:
            held, best = trial, found
    out = _scan(plan, tables, buffers | caches, held, hw)
    return _widen(out, lambda: _scan(plan, tables, buffers | caches, held, hw), hw)


def _widen(
    out: list[StepTables], scan: Callable[[], list[StepTables]], hw: Hardware
) -> list[StepTables]:
    """Reserve a wider window (:attr:`Table.floor`) for the tables ``out`` still
    re-reads, the most DRAM rows saved first, where ``scan`` run again finds no
    more steps that do not fit and fewer rows moved: first with the same
    hand-overs resident, then for what is still re-read with one spilled if
    that moves fewer (its rows count). A prefetch given up counts as the rows of its bank."""

    def burden(found: list[StepTables]) -> tuple[int, int]:
        errors, unfetched, rows = _burden(found)
        return errors, rows + unfetched * hw.bank_rows

    def resident(found: list[StepTables]) -> set[str | None]:
        return {t.buffer for st in found for t in st.tables if t.resident}

    best, kept = burden(out), resident(out)
    for spill in (False, True):
        reread = [
            (max(saved for _, saved in more), st.position, t, more)
            for st in out
            for t in st.tables
            if (more := _more_banks(t, hw))
        ]
        for _, _, t, more in sorted(reread, key=lambda r: (-r[0], r[1], r[2].tensor)):
            for banks, _ in more:
                before, t.floor = t.floor, banks
                trial = scan()
                if burden(trial) < best and (spill or resident(trial) == kept):
                    best, out = burden(trial), trial
                else:
                    t.floor = before
        out = scan()
    return out


def _caches(plan: Plan, tables: Mapping[int, list[Table]], hw: Hardware) -> dict[str, _Buffer]:
    """Each cache as a buffer live at every step, whole with its overhead rows."""
    rows = {b: plan.buffers[b] for b in plan.persistent}
    for t in (t for step in tables.values() for t in step):
        if t.buffer in rows:
            rows[t.buffer] = max(rows[t.buffer], t.rows + t.overhead_rows)
    return {b: _Buffer(0, (len(plan.units),), hw.whole(n)) for b, n in rows.items()}


def _burden(tables: list[StepTables]) -> tuple[int, int, int]:
    """What the caches held are weighed by (the module docstring's rule)."""
    return (
        sum(bool(st.errors) for st in tables),
        sum(st.unfetched for st in tables),
        sum(st.dram_reads + st.dram_writes for st in tables),
    )


def held_caches(plan: Plan, tables: Sequence[StepTables]) -> set[str]:
    """The caches :func:`bank_scan` holds in the banks from call to call."""
    used = {t.buffer for st in tables for t in st.tables if t.resident and t.buffer}
    return used & set(plan.persistent)


def kept_ids(plan: Plan, tables: Sequence[StepTables]) -> dict[str, int]:
    """The table ID each held cache has in every step: from the highest down
    (a hardwired CR names the lowest)."""
    held = held_caches(plan, tables)
    return {b: MAX_TABLES - 1 - i for i, b in enumerate(b for b in plan.persistent if b in held)}


def _scan(
    plan: Plan,
    tables: Mapping[int, list[Table]],
    buffers: Mapping[str, _Buffer],
    held: frozenset[str],
    hw: Hardware,
) -> list[StepTables]:
    """:func:`bank_scan` with the caches ``held`` in the banks throughout, the others streamed."""
    position = plan.positions()
    steps = plan.steps
    resident = {b for b in buffers if b not in plan.persistent} if hw.handover else set()
    resident |= held
    out = [StepTables(s, position[s.index], tables[s.index]) for s in steps]
    following: list[list[Table] | None] = [tables[s.index] for s in steps[1:]]
    following += [None] * bool(steps)  # the last step has no next one
    order: list[str] = []  # the buffers spilled, in turn
    i = 0
    while i < len(out):
        st, here = out[i], out[i].position
        _cost(st, following[i], resident, buffers, hw)
        live = [b for b in resident - held if buffers[b].live(here)]
        if (st.banks <= hw.banks and st.ids <= hw.max_tables) or not live:
            i += 1
            continue
        spilled = max(
            live, key=lambda b: ((buffers[b].next_use(here) - here) * buffers[b].banks, b)
        )
        resident.discard(spilled)
        order.append(spilled)
        # Spilled, the buffer costs its writer a table and each reader's
        # predecessor a prefetch bank: steps from its writer on are checked again.
        i = next(j for j, s in enumerate(out) if s.position >= buffers[spilled].born)
    resident = _unspill(out, following, resident, order, buffers, hw)
    for st, nxt in zip(out, following, strict=True):
        _cost(st, nxt, resident, buffers, hw)
        _drop_prefetch(st, hw)
        _upgrade(st, hw)
        for t in st.tables:
            _traffic(t, hw)
        st.errors = _errors(st, hw)
    return out


def _unspill(
    out: list[StepTables],
    following: list[list[Table] | None],
    resident: set[str],
    order: list[str],
    buffers: Mapping[str, _Buffer],
    hw: Hardware,
) -> set[str]:
    """``resident`` with every spill a later one made needless undone (the
    latest first): a buffer goes back to its banks when every step still
    fits, and none that does not fit gets worse."""

    def costs(kept: set[str]) -> list[tuple[int, int]]:
        found = []
        for st, nxt in zip(out, following, strict=True):
            _cost(st, nxt, kept, buffers, hw)
            found.append((st.banks, st.ids))
        return found

    def fits(cost: tuple[int, int]) -> bool:
        return cost[0] <= hw.banks and cost[1] <= hw.max_tables

    now = costs(resident)
    for buffer in reversed(order):
        trial = costs(resident | {buffer})
        if all(
            fits(t) or (not fits(n) and t[0] <= n[0] and t[1] <= n[1])
            for t, n in zip(trial, now, strict=True)
        ):
            resident, now = resident | {buffer}, trial
    return resident


def _drop_prefetch(st: StepTables, hw: Hardware) -> None:
    """Give up the prefetch banks ``st`` is over by, if that makes it fit."""
    over = st.banks - hw.banks
    if 0 < over <= st.prefetch:
        st.prefetch -= over
        st.unfetched = over


def _upgrade(st: StepTables, hw: Hardware) -> None:
    """Give spare banks to the streamed tables that move the same rows most often."""
    while True:
        spare = hw.banks - st.banks
        gains = [
            (saved / (banks - t.banks), -i, banks)
            for i, t in enumerate(st.tables)
            for banks, saved in _more_banks(t, hw)
            if banks - t.banks <= spare
        ]
        if not gains:
            return
        _, i, banks = max(gains)
        t = st.tables[-i]
        t.banks, t.whole = banks, banks >= hw.whole(t.rows + t.overhead_rows)


def _traffic(t: Table, hw: Hardware) -> None:
    t.loads = 1 if t.resident or t.same_as is not None else _loads(t, t.banks, hw)
    t.dram_reads = t.dram_writes = 0
    if t.kind == "scratch_pad" or t.resident or t.same_as is not None:
        return
    if t.kind == "write_only":
        t.dram_writes = t.rows * t.loads
    else:
        t.dram_reads = t.rows * t.loads
    if t.kind == "read_write":  # whole banks drain: the rows it did not change too
        t.dram_writes = t.dram_reads


def _errors(st: StepTables, hw: Hardware) -> list[str]:
    out = []
    if st.banks > hw.banks:
        own = ", ".join(f"{t.tensor} {t.banks}" for t in st.tables if t.banks and not t.resident)
        out.append(
            f"needs {st.banks - st.prefetch} banks > {hw.banks} "
            f"(tables: {own}; resident buffers {st.held_banks}): "
            f"{(st.banks - st.prefetch) * hw.bank_rows} rows of {hw.banks * hw.bank_rows}"
        )
    if st.ids > hw.max_tables:
        out.append(f"{st.ids} tables > {hw.max_tables} table IDs")
    return out
