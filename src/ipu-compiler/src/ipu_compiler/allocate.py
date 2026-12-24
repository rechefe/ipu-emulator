"""The rows of every buffer and every step's own regions, and the banks.

The emulator's flat XMEM stands for DRAM: every buffer has its rows there
(its home when it is spilled), and each step's tables are bound to them
(``ReferenceModel.bind_tables``: a CR holds a table ID, the access is
``{table, offset}``). The Cache Unit's 16 banks are budgeted by
:func:`ipu_compiler.memory.bank_scan` (resident or spilled hand-overs, a
linear scan); a step that does not fit them fails the allocation.

The compiler places everything; the harness runs each step at the rows it
is given (``Chain.run(..., at=...)``) and checks them: a step that would
write a tensor the chain holds fails before it runs.

Each piece of XMEM is a :class:`Block`, live over a span of the plan's units:

* a buffer (a step's output) from the unit that first
  writes it to its last reader (a graph result: to the end), with the
  overhead rows its writers walk past it; pinned where its writer's
  kernel.toml pins that output (``row =``);
* a persistent buffer (a cache the module writes in place): live in every
  unit, so its rows are its alone, the same in every call. This is its home in
  DRAM; whether it also stays in the banks from call to call is
  :func:`ipu_compiler.memory.bank_scan`'s to say;
* a step's own region (an input the host writes, a scratch region, an
  output no value is bound to), over that step alone, with its table's
  overhead rows past it.

A resident input is no block of its own: it is read where its buffer is, and
two inputs may be the same rows. Blocks are placed by *greedy by size*
(Pisarchyk and Lee, "Efficient Memory Management for Deep Neural Net
Inference", 2020: TensorFlow Lite's and ONNX Runtime's arena planners): the
largest first, each at the lowest row no block it is live with takes. A
region a kernel pins to a row (``row =`` in kernel.toml) is placed first,
there.

The persistent buffers have their homes before any of that, by a rule of the
caches alone (:func:`homes`): from the last row of DRAM down, in the module's
order, whole banks each. Two plans of one module, a prompt's and a single
token's, then keep a cache in the same rows, and one can go on where the
other stopped (:class:`ipu_compiler.execute.Session`). A plan made for another's
caches (:attr:`ipu_compiler.units.Plan.beside`) has them where that plan does,
its own caches below them, and leaves those it does not use alone.

Every block is whole for its live range: DRAM is not the constraint the
banks are, so this is the plain arena placement; the banks are
:mod:`ipu_compiler.memory`'s.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from ipu_compiler.memory import Hardware, StepTables, bank_scan, held_caches, kept_ids
from ipu_compiler.units import Plan, Step
from ipu_harness.packing import stored_rows
from ipu_harness.table_ids import MAX_TABLES, PINNED
from ipu_harness.tables import overhead_rows
from ipu_isa.formats import ElementFormat, addressable_rows

__all__ = [
    "AllocationError", "Block", "Memory", "allocate", "blocks", "verify", "verify_persistent",
]  # fmt: skip


class AllocationError(ValueError):
    """The plan does not fit: its live buffers in DRAM, or a step's tables in the banks."""


@dataclass(frozen=True)
class Block:
    """Rows live over units ``first .. last`` (indices in ``Plan.units``).

    Attributes:
        name: A buffer's name, or ``step<i>.<tensor>`` for a step's own region.
        rows: The rows it takes, overhead rows included.
        first: The first unit it is live in.
        last: The last.
        pin: The row a kernel pins it to (``None``: free).
    """

    name: str
    rows: int
    first: int
    last: int
    pin: int | None = None

    def live_with(self, other: Block) -> bool:
        return self.first <= other.last and other.first <= self.last


@dataclass
class Memory:
    """Where everything is.

    Attributes:
        base: Each block's first row, by name.
        regions: Each step's regions it writes (an input the host writes, an
            output, a scratch region), by step index then tensor name: the
            rows ``Chain.run`` is given (``at``).
        peak: The rows in use at the fullest unit, the caches' homes among them.
        capacity: The rows XMEM (here: DRAM) has.
        tables: Each step's tables on the banks (:func:`ipu_compiler.memory.bank_scan`).
        table_ids: The table ID each cache held in the banks from call to call
            has in every step (:func:`ipu_compiler.memory.kept_ids`).
        working: The first row past everything that is no cache.
    """

    base: dict[str, int] = field(default_factory=dict)
    regions: dict[int, dict[str, int]] = field(default_factory=dict)
    peak: int = 0
    capacity: int = 0
    tables: list[StepTables] = field(default_factory=list)
    table_ids: dict[str, int] = field(default_factory=dict)
    working: int = 0


def allocate(
    plan: Plan,
    fmt: ElementFormat = ElementFormat.FP32,
    *,
    capacity: int | None = None,
    hw: Hardware | None = None,
) -> Memory:
    """Place every buffer and every step's own regions, and budget the banks.

    Args:
        plan: The plan.
        fmt: The format its rows are stored in.
        capacity: The rows to fit in; XMEM's in ``fmt`` by default.
        hw: The banks (:class:`ipu_compiler.memory.Hardware` by default).

    Raises:
        AllocationError: They do not fit, or a step's tables do not fit the
            banks with its hand-overs spilled.
    """
    found = blocks(plan)
    capacity = addressable_rows(fmt) if capacity is None else capacity
    kept = homes(plan, capacity)
    lowest = _lowest(plan, capacity)
    working = [b for b in found if b.name not in kept]
    base = _place(working) | kept
    memory = Memory(base=base, capacity=capacity)
    memory.working = max((base[b.name] + b.rows for b in working), default=0)
    memory.peak = memory.working + capacity - lowest
    if memory.peak > capacity:
        worst = max(working or found, key=lambda b: base[b.name] + b.rows)
        raise AllocationError(
            f"the plan needs {memory.peak} XMEM rows ({worst.name} ends there), XMEM has {capacity}"
        )
    for unit in plan.units:
        if isinstance(unit, Step):
            memory.regions[unit.index] = _regions(unit, base)
    verify(plan, memory)
    memory.tables = bank_scan(plan, hw)
    for st in memory.tables:
        if st.errors:
            raise AllocationError(f"step {st.step.index} ({st.step.kernel}): {st.errors[0]}")
    memory.table_ids = kept_ids(plan, memory.tables)
    verify_persistent(plan, memory)
    return memory


def blocks(plan: Plan) -> list[Block]:
    """Every block of ``plan`` (see the module docstring)."""
    own = [
        block
        for i, unit in enumerate(plan.units)
        if isinstance(unit, Step)
        for block in _own(unit, i)
    ]
    pins: dict[str, int] = {}
    rows = dict(plan.buffers)  # a writer's overhead rows past its output are the buffer's too
    for step in plan.steps:
        overhead = _overhead(step)
        for name, placed in step.outputs.items():
            if name in step.case.pins:
                pins[placed.buffer] = step.case.pins[name]
            end = placed.first_row + _written(step, name) + overhead.get(name, 0)
            rows[placed.buffer] = max(rows[placed.buffer], end)
    buffers = [
        Block(name, rows[name], life.born, life.last, pins.get(name))
        for name, life in plan.lifetimes().items()
    ]
    return buffers + own


def _overhead(step: Step) -> dict[str, int]:
    """The overhead rows of each of ``step``'s tables, at every position."""
    out: dict[str, int] = {}
    for case in step.spans:
        for name, rows in overhead_rows(case).items():
            out[name] = max(out.get(name, 0), rows)
    return out


def _written(step: Step, name: str) -> int:
    """The rows ``step``'s kernel stores its tensor ``name`` in."""
    return stored_rows(step.manifest.tensors[name], step.case)


def _own(step: Step, i: int) -> Iterable[Block]:
    """``step``'s own regions: every tensor of its kernel but its resident
    inputs and its bound outputs (they are buffers)."""
    case = step.case
    overhead = _overhead(step)
    resident = {e.tensor for e in step.inputs if e.kind == "resident"}
    for name, tensor in case.manifest.tensors.items():
        if name in resident or name in step.outputs:
            continue
        rows = stored_rows(tensor, case) + overhead.get(name, 0)
        yield Block(f"step{step.index}.{name}", rows, i, i, case.pins.get(name))


#: Rows past a cache that its home leaves free: a kernel's prefetch runs at most
#: a channel past its last row (65536 places, the most a channel has, take 512).
CACHE_MARGIN = 512


def homes(plan: Plan, capacity: int) -> dict[str, int]:
    """The first DRAM row of each persistent buffer (the module docstring's rule)."""
    out, end = {}, capacity
    if plan.beside is not None:
        out, end = _homes_of(plan, plan.beside, capacity), _lowest(plan.beside, capacity)
    for buffer in (b for b in plan.persistent if b not in out):
        end -= Hardware.bank_rows * -(-(plan.buffers[buffer] + CACHE_MARGIN) // Hardware.bank_rows)
        out[buffer] = end
    return out


def _homes_of(plan: Plan, other: Plan, capacity: int) -> dict[str, int]:
    """The homes of ``plan``'s caches that ``other`` or a plan beside it keeps."""
    found: dict[str, int] = {}
    at: Plan | None = other
    while at is not None:
        theirs, rows = {v: b for b, v in at.persistent.items()}, homes(at, capacity)
        named = {name: rows[theirs[v]] for name, v in at.states().items() if v in theirs}
        found, at = named | found, at.beside
    names = {v: name for name, v in plan.states().items()}
    return {b: found[names[v]] for b, v in plan.persistent.items() if names[v] in found}


def _lowest(plan: Plan, capacity: int) -> int:
    """The first row of the caches' homes, those of the plans beside it included."""
    mine = min(homes(plan, capacity).values(), default=capacity)
    return mine if plan.beside is None else min(mine, _lowest(plan.beside, capacity))


def _place(blocks: list[Block]) -> dict[str, int]:
    """Greedy by size: pinned blocks at their rows, then the largest first, each at the lowest row free of every block it is live with."""
    base: dict[str, int] = {}
    done: list[Block] = []
    order = sorted(blocks, key=lambda b: (b.pin is None, -b.rows, b.first, b.name))
    for block in order:
        if block.pin is not None:
            base[block.name] = block.pin
        else:
            row = 0
            taken = sorted(
                (base[d.name], base[d.name] + d.rows) for d in done if d.live_with(block)
            )
            for start, end in taken:
                if row + block.rows <= start:
                    break
                row = max(row, end)
            base[block.name] = row
        done.append(block)
    return base


def _regions(step: Step, base: dict[str, int]) -> dict[str, int]:
    """The rows ``Chain.run`` places ``step``'s written regions at."""
    out = {}
    resident = {e.tensor for e in step.inputs if e.kind == "resident"}
    for name in step.case.manifest.tensors:
        if name in resident or name in step.case.pins:
            continue  # read where it is / placed by kernel.toml
        if name in step.outputs:
            placed = step.outputs[name]
            out[name] = base[placed.buffer] + placed.first_row
        else:
            out[name] = base[f"step{step.index}.{name}"]
    return out


def verify(plan: Plan, memory: Memory) -> None:
    """Check ``memory`` against ``plan``: no two blocks live in one unit share
    a row, each pinned block is at its pin, every block is within capacity,
    every step's regions (the rows ``Chain.run`` is given) are its blocks'
    rows, so what was checked is what runs, and lie inside them: an output
    with its overhead rows inside its buffer, a resident read inside the
    buffer it reads.

    Raises:
        AllocationError: Naming the first violation.
    """
    found = sorted(blocks(plan), key=lambda b: memory.base[b.name])
    for i, a in enumerate(found):
        start = memory.base[a.name]
        if a.pin is not None and start != a.pin:
            raise AllocationError(f"{a.name} is at row {start}, pinned to {a.pin}")
        if start + a.rows > memory.capacity:
            raise AllocationError(f"{a.name} ends past XMEM ({memory.capacity} rows)")
        for b in found[i + 1 :]:
            if memory.base[b.name] >= start + a.rows:
                break  # sorted by base: no later block reaches a's rows
            if a.live_with(b):
                raise AllocationError(
                    f"{a.name} (rows {start}..{start + a.rows - 1}) and {b.name} "
                    f"(from row {memory.base[b.name]}) are live together"
                )
    for unit in plan.units:
        if isinstance(unit, Step) and memory.regions.get(unit.index) != _regions(unit, memory.base):
            raise AllocationError(
                f"step {unit.index}: its regions {memory.regions.get(unit.index)} are not "
                f"the rows its blocks were given"
            )
    _extents(plan, memory, {b.name: b.rows for b in found})


def verify_persistent(plan: Plan, memory: Memory) -> None:
    """Every persistent buffer has DRAM rows no other block of any unit takes.
    One held in the banks is held at every step, under a table ID of its own
    that no hardwired CR names; the others have none between their steps.

    Raises:
        AllocationError: Naming the first violation.
    """
    found = blocks(plan)
    for kept in (b for b in found if b.name in plan.persistent):
        start = memory.base[kept.name]
        if (kept.first, kept.last) != (0, len(plan.units)):
            raise AllocationError(f"the cache {kept.name} is not live in every unit")
        for b in found:
            row = memory.base[b.name]
            if b is not kept and row < start + kept.rows and start < row + b.rows:
                raise AllocationError(f"{b.name} takes rows of the cache {kept.name}")
    held, ids = held_caches(plan, memory.tables), memory.table_ids
    if set(ids) != held or len(set(ids.values())) != len(ids):
        raise AllocationError(f"the held caches {sorted(held)} have not a table ID each: {ids}")
    if any(i not in range(MAX_TABLES) or i in PINNED.values() for i in ids.values()):
        raise AllocationError(f"the caches' table IDs {ids}: one is no free ID")
    for st in memory.tables:
        streamed = {t.buffer for t in st.tables if t.buffer in held and not t.resident}
        if streamed:
            raise AllocationError(f"step {st.step.index} streams the held cache {min(streamed)}")


def _extents(plan: Plan, memory: Memory, size: dict[str, int]) -> None:
    """Every row a unit touches in a buffer lies inside the buffer's block."""

    def inside(what: str, buffer: str, first: int, rows: int) -> None:
        if first < 0 or first + rows > size[buffer]:
            raise AllocationError(
                f"{what}: rows {first}..{first + rows - 1} of {buffer}, "
                f"which has {size[buffer]} (at row {memory.base[buffer]})"
            )

    for unit in plan.units:
        if isinstance(unit, Step):
            overhead = _overhead(unit)
            for name, placed in unit.outputs.items():
                rows = _written(unit, name) + overhead.get(name, 0)
                inside(f"step {unit.index} writes {name}", placed.buffer, placed.first_row, rows)
            for e in unit.inputs:
                if e.kind == "resident" and e.value is not None:
                    buffer = plan.placed[e.value].buffer
                    inside(f"step {unit.index} reads {e.tensor}", buffer, e.first_row, e.rows)
