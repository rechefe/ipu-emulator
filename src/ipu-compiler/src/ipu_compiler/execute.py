"""Run a :class:`~ipu_compiler.planner.Plan` on the emulator, through one
:class:`~ipu_harness.chain.Chain`.

Every row is the compiler's (:func:`~ipu_compiler.allocate.allocate`): each
:class:`~ipu_compiler.units.Step` is a ``Chain.run`` with every region it
writes at its allocated row (``at``). A ``resident`` input is the producer's
rows (a :meth:`~ipu_harness.chain.Resident.slice` for an alias, relabelled with
the reader's pack: the planner proved the two storages equal; two inputs may
be the same rows), every other input is written by the host, in the reader's
layout. A step's outputs are held until their last reader runs, then
released, so the chain checks the allocation: a step that would write a held
tensor fails before it runs. Host ops run on torch, in float64, their tensor
inputs read back from XMEM.

With ``check``, every step is also held to its kernel's own golden (the
kernel's reference over the inputs it was given) and its XMEM accesses to its
``[tables]``; and every input a step reads in place is checked exactly: what
its producers wrote (read back right after each ran, decoded with the
storage it was written in), through the index ops between (exact), laid out as
the reader takes it, must be the rows it reads, bit for bit. That checks the
planner's comparison of the two layouts by its result, and that nothing wrote
those rows since. Both layouts come from the patterns' views
(:meth:`~ipu_compiler.patterns.Binding.stored`): a view wrong on both sides
alike shows only in the comparison with torch. A step that does not halt ends the run. The caller
compares the model's output with torch's.

A :class:`Session` runs a plan call after call on one chain, and may share its
state with another plan's (a prompt's caches, read by an action expert). What the module
writes in place is its state: a cache a kernel appends to
(:attr:`~ipu_compiler.units.Plan.persistent`) is written into XMEM once, before the first
call, and stays there, at the same rows; anything else it writes (a counter)
the host keeps. Only the kernel parameters read from the call's position
change from call to call (:mod:`ipu_compiler.positions`); every one is
checked before the first step runs, so a refused call changes nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ipu_compiler import relayout, storage
from ipu_compiler.allocate import Memory, allocate
from ipu_compiler.host import host_eval
from ipu_compiler.patterns import Binding
from ipu_compiler.storage import ALIAS_OPS
from ipu_compiler.units import Elided, HostOp, Placed, Plan, Step
from ipu_harness.chain import Chain, Resident
from ipu_harness.params import plan_case
from ipu_harness.runner import RunOptions
from ipu_harness.tables import Finding
from ipu_isa.formats import ElementFormat

__all__ = ["Run", "Session", "StepRun", "execute"]


@dataclass(frozen=True)
class StepRun:
    """One step's run: its cycles and whether its golden held."""

    index: int
    kernel: str
    cycles: int
    passed: bool
    detail: str = ""
    halted: bool = True


@dataclass
class Run:
    """A plan's run on the emulator."""

    outputs: list[np.ndarray]
    steps: list[StepRun] = field(default_factory=list)
    #: The new value of each input or buffer the module writes in place, by its
    #: value's name; a :class:`Session` leaves out the caches that stay in XMEM
    #: (:meth:`Session.state` reads one).
    mutated: dict[str, np.ndarray] = field(default_factory=dict)
    #: The kernel inputs the host wrote between steps (the seams into kernels).
    host_writes: int = 0
    retags: int = 0
    #: The caller's comparison with torch: max |error|, and the output's max |value|.
    error: float | None = None
    scale: float | None = None

    @property
    def cycles(self) -> int:
        return sum(s.cycles for s in self.steps)

    @property
    def passed(self) -> bool:
        return all(s.passed for s in self.steps)


def _shared(step: Step, finding: Finding, placed: Mapping[str, Placed]) -> bool:
    """``finding`` is two of ``step``'s tables overlapping because both read one
    buffer in place (``conv(y) + y``, or two overlapping slices of it): one
    table under two CRs, which a table ID that outlives its kernel allows (the
    README's memory design; :func:`ipu_compiler.memory.bank_scan` counts it once)."""
    if finding.other is None:
        return False
    read = {
        e.tensor: placed[e.value].buffer
        for e in step.inputs
        if e.kind == "resident" and e.value is not None
    }
    here, other = read.get(finding.table), read.get(finding.other)
    return here is not None and here == other


def cycle_limit(step: Step) -> int:
    """The cycles after which ``step`` counts as one that does not halt: ten
    times its predicted ones (a 7x7 convolution of an image takes millions),
    at least :data:`LEAST_LIMIT`, and :data:`UNPREDICTED_LIMIT` without a prediction."""
    if step.predicted is None:
        return UNPREDICTED_LIMIT
    return max(LEAST_LIMIT, int(10 * step.predicted))


LEAST_LIMIT, UNPREDICTED_LIMIT = 1_000_000, 50_000_000


class _Executor:
    def __init__(self, plan: Plan, check: bool, memory: Memory | None) -> None:
        if plan.fmt != ElementFormat.FP32:
            raise ValueError(f"the executor runs FP32 plans; this one is {plan.fmt!r}")
        self.plan, self.check = plan, check
        self.memory = memory or allocate(plan, ElementFormat.FP32)
        # With check, each step's XMEM accesses are held to its [tables] too.
        self.options = RunOptions(tables=check)
        self.chain = Chain(ElementFormat.FP32, options=self.options)
        self.host_writes = 0
        self.at_run_time: dict[int, dict[str, int]] = {}  # step -> its parameters this call
        self.wrote_cache = False  # a step of this call has begun to write one
        self.buffers: dict[str, Resident] = {}
        self.host: dict[str, torch.Tensor] = {}
        # What each step wrote, read back right after it ran (the hand-over check's).
        self.written: dict[str, torch.Tensor] = {}
        self.derived: dict[str, torch.Tensor] = {}  # values the check derived from those
        self.done_with = _done_with(plan)
        self.last = {b: life.last for b, life in plan.lifetimes().items()}
        self.constants = {
            name: _wide(torch.from_numpy(value.data))
            for name, value in plan.graph.values.items()
            if value.data is not None
        }

    # --- calls -----------------------------------------------------------------------

    def begin(self, given: Mapping[str, torch.Tensor]) -> None:
        """Start a call on ``given``, the host's values: nothing of the call
        before is left but the caches.

        Raises:
            PositionError: A cache's position is none it has; nothing has run.
            PlanError: The kernel refuses it.
        """
        host = {**self.constants, **{n: _wide(t) for n, t in given.items()}}
        at_run_time = {s.index: self.positions(s, host) for s in self.plan.steps}
        self.host, self.at_run_time, self.host_writes = host, at_run_time, 0
        self.written, self.derived, self.wrote_cache = {}, {}, False

    def note_shared(self) -> None:
        """What another plan's caches hold as the call starts: the hand-over
        check holds each read of one to it."""
        if self.check:
            for buffer, cache in self.plan.persistent.items():
                if cache in self.plan.graph.shared and buffer in self.buffers:
                    self.written[cache] = self.read(cache)

    def release_results(self) -> None:
        """Release what the call held to its end: the caches alone stay."""
        self.host, self.written, self.derived = {}, {}, {}
        for buffer in [b for b in self.buffers if b not in self.plan.persistent]:
            self.chain.release(self.buffers.pop(buffer))

    def positions(self, step: Step, host: Mapping[str, torch.Tensor]) -> dict[str, int]:
        """``step``'s run-time parameters, from the values the host was given."""
        found = {
            name: position.first(self.integers(position.value, host))
            for name, position in step.match.runtime.items()
        }
        if found:
            plan_case(step.manifest, {**step.case.params, **found}, step.case.format)
        return found

    def take(self, cache: str, rows: Resident) -> None:
        """Keep ``cache`` in ``rows``, which the chain holds, under its table ID."""
        buffer = self.plan.placed[cache].buffer
        self.buffers[buffer] = rows
        if buffer in self.memory.table_ids:
            self.chain.keep_id(rows, self.memory.table_ids[buffer])

    def integers(self, value: str, host: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``value``, computed from ``host`` ahead of the units that make it."""
        if value in host:
            return host[value]
        node = self.plan.graph.producer(value)
        assert node is not None, value  # an input is given
        return host_eval(node, {v: self.integers(v, host) for v in node.reads})

    def keep(self, cache: str, contents: torch.Tensor) -> Resident:
        """Write ``cache``'s contents into its rows (the host, once: before a
        first call, or when the caller replaces them)."""
        at = self.plan.placed[cache]
        rows = storage.to_rows(contents.detach().double().numpy(), at.storage)
        if at.buffer not in self.buffers:
            pack = _written_as(self.plan, cache)
            self.take(cache, self.chain.reserve(at.rows, pack=pack, at=self.memory.base[at.buffer]))
        self.chain.write(rows, at=self.buffers[at.buffer])
        return self.buffers[at.buffer]

    def expected(self, value: str) -> torch.Tensor:
        """``value`` as its producers left it: what a step wrote (read back
        right after it ran), or the host's value, through index ops only
        (exact): what the hand-over check compares with."""
        for held in (self.written, self.host, self.derived):
            if value in held:
                return held[value]
        node = self.plan.graph.producer(value)
        assert node is not None and node.op in ALIAS_OPS, value
        args = {a: self.expected(a) for a in node.reads}
        self.derived[value] = host_eval(node, args)
        return self.derived[value]

    # --- XMEM ------------------------------------------------------------------------

    def resident(self, value: str, pack: str | None) -> Resident:
        """``value``'s rows, laid out as a reader with ``pack`` takes them."""
        at = self.plan.placed[value]
        whole = self.buffers[at.buffer]
        part = (
            whole
            if (at.first_row == 0 and at.rows == whole.rows)
            else whole.slice(at.first_row, at.rows)
        )
        return part if part.pack == pack else replace(part, pack=pack, parent=part)

    def read(self, value: str) -> torch.Tensor:
        """``value`` read back from XMEM."""
        at = self.plan.placed[value]
        rows = self.chain.read(self.resident(value, self.buffers[at.buffer].pack))
        return self.contents(value, rows)

    def contents(self, value: str, rows: np.ndarray) -> torch.Tensor:
        """``value``, from its rows."""
        shape = self.plan.graph.values[value].shape
        return torch.from_numpy(storage.to_tensor(rows, self.plan.placed[value].storage, shape))

    def value(self, name: str) -> torch.Tensor:
        return self.host[name] if name in self.host else self.read(name)

    # --- units -----------------------------------------------------------------------

    def inputs(self, step: Step) -> tuple[dict[str, np.ndarray | Resident], list[str]]:
        """``step``'s inputs (resident rows, or values the host writes), and
        what the hand-over check found wrong with the resident ones."""
        tensors = step.manifest.tensors
        inputs: dict[str, np.ndarray | Resident] = {}
        wrong: list[str] = []
        for edge, binding in zip(step.inputs, step.match.inputs, strict=True):
            pack = tensors[binding.tensor].pack
            if edge.kind == "resident":
                assert edge.value is not None
                inputs[binding.tensor] = part = self.resident(edge.value, pack)
                if self.check:
                    wrong += self.handover(step, binding, part)
                continue
            self.host_writes += edge.seam
            if edge.value is None:
                values = np.asarray(binding.const, dtype=np.float64)
            else:
                values = self.value(edge.value).double().numpy()
            inputs[binding.tensor] = np.asarray(binding.view(values), dtype=np.float64)
        return inputs, wrong

    def step(self, step: Step) -> StepRun:
        inputs, wrong = self.inputs(step)
        at: dict[str, int | Resident] = dict(self.memory.regions[step.index])
        caches = {n: p for n, p in step.outputs.items() if p.buffer in self.plan.persistent}
        for name, placed in caches.items():
            at[name] = self.buffers[placed.buffer]
        if caches:  # the chain refuses such an input too, but may not say it wrote nothing
            for name, given in inputs.items():
                if isinstance(given, np.ndarray) and not _held(given):
                    raise ValueError(
                        f"{step.kernel}: input {name} holds a value that is not finite in FP32"
                    )
            self.wrote_cache = True
        params = {**step.case.params, **self.at_run_time[step.index]}
        self.chain.options = replace(self.options, max_cycles=cycle_limit(step))
        ran = self.chain.run(step.manifest, params, inputs, check=self.check, at=at)
        result = ran.result
        if not result.halted:  # no outputs to hold: the run stops here
            cycles, detail = int(result.cycles), result.describe()
            return StepRun(step.index, step.kernel, cycles, False, detail, halted=False)
        for name, placed in step.outputs.items():
            self.buffers[placed.buffer] = self.chain.hold(ran.resident[name])
        if self.check:
            for b in step.match.outputs:
                assert b.value is not None
                self.written[b.value] = self.read(b.value)
            wrong += self.moved(step)
        if self.check and result.tables is not None:
            errors = result.tables.errors
            wrong += [f.describe() for f in errors if not _shared(step, f, self.plan.placed)]
        passed = (result.passed if self.check else True) and not wrong
        detail = "" if passed else "; ".join([*wrong, result.describe()])
        return StepRun(step.index, step.kernel, int(result.cycles), passed, detail)

    def handover(self, step: Step, binding: Binding, part: Resident) -> list[str]:
        """The rows ``step`` reads in place for ``binding``, against what its
        producers wrote laid out as the kernel takes it, bit for bit
        (:data:`numpy.float32`, XMEM's FP32): independent of the planner's
        :func:`storage.same`, not of the two bindings' views."""
        assert binding.value is not None
        layout = binding.stored(self.plan.graph, step.case)
        held = layout > 0  # padding lanes are the producer's own: no reader takes them
        want = storage.to_rows(self.expected(binding.value).double().numpy(), layout)[held]
        got = self.chain.read(part).reshape(layout.shape)[held]
        want, got = want.astype(np.float32), got.astype(np.float32)
        if np.array_equal(got, want, equal_nan=True):
            return []
        wrong = int(np.count_nonzero(~((got == want) | (np.isnan(got) & np.isnan(want)))))
        return [
            f"{binding.tensor} read in place is not what wrote {binding.value}: "
            f"{wrong} of {want.size} elements differ"
        ]

    def moved(self, step: Step) -> list[str]:
        """A conversion's result (:mod:`ipu_compiler.relayout`) is what its node
        makes of the value it reads, bit for bit: its golden only says it moved the rows its
        parameters name."""
        node = self.plan.graph.node(step.match.nodes[0])
        if node.op != relayout.OP:
            return []
        (x,), (y,) = step.match.inputs, step.match.outputs
        assert x.value is not None and y.value is not None
        made = host_eval(node, {x.value: self.expected(x.value)})
        want, got = made.float(), self.written[y.value].float()
        if torch.equal(torch.nan_to_num(got), torch.nan_to_num(want)):
            return []
        return [f"{step.match.label}: {int((got != want).sum())} elements are not {x.value}'s"]

    def host_op(self, op: HostOp) -> None:
        args = {}
        for name in op.node.reads:
            args[name] = self.value(name)
        self.host[op.node.out] = _wide(host_eval(op.node, args))

    def elided(self, unit: Elided) -> None:
        if unit.on == "host":
            source = {unit.source: self.host[unit.source]}
            self.host[unit.node.out] = _wide(host_eval(unit.node, source))

    def release(self, index: int) -> None:
        for value in self.done_with[index]:
            for held in (self.host, self.written, self.derived):
                held.pop(value, None)
        for buffer, last in self.last.items():
            if last == index and buffer in self.buffers:
                self.chain.release(self.buffers.pop(buffer))


def _asked_by(unit: Step | HostOp | Elided) -> list[str | None]:
    """The values ``unit`` reads, and the check of it those it writes."""
    if isinstance(unit, Step):
        bound = (*unit.match.inputs, *unit.match.outputs)
        return [*(e.value for e in unit.inputs), *(b.value for b in bound)]
    return list(unit.node.reads) if isinstance(unit, HostOp) else [unit.source]


def _done_with(plan: Plan) -> list[list[str]]:
    """For each unit, the values nothing asks for after it: what a call may
    drop there (the outputs, and what the module writes in place, stay)."""
    last: dict[str, int] = {}

    def asked(value: str, index: int) -> None:
        last[value] = index
        node = plan.graph.producer(value)
        if node is not None and node.op in ALIAS_OPS:  # ``expected`` goes back through it
            for read in node.reads:
                asked(read, index)

    for i, unit in enumerate(plan.units):
        for value in _asked_by(unit):
            if value is not None:
                asked(value, i)
    kept = {*plan.graph.outputs, *plan.graph.mutated.values()}
    done: list[list[str]] = [[] for _ in plan.units]
    for value, i in last.items():
        if value not in kept:
            done[i].append(value)
    return done


def _written_as(plan: Plan, cache: str) -> str | None:
    """The pack the step that writes ``cache`` lays it out with, in ``plan``
    or, where it only reads it, in a plan beside it."""
    name = plan.graph.values[cache].target or cache
    at: Plan | None = plan
    while at is not None:
        value = at.states().get(name)
        for step in at.steps:
            for b in step.match.outputs:
                if b.over is not None and b.over == value:
                    return step.manifest.tensors[b.tensor].pack
        at = at.beside
    raise AssertionError(f"no plan writes {cache}")


def _held(values: np.ndarray) -> bool:
    """Whether FP32 holds every one of ``values`` as a finite number."""
    with np.errstate(over="ignore"):
        return bool(np.isfinite(values.astype(np.float32)).all())


def _wide(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` in float64 if it is floating: every host value is, so an op
    that makes its own tensor (``torch.randn(n)``, float32) mixes with them."""
    return tensor.double() if tensor.is_floating_point() else tensor


@dataclass(eq=False)
class _State:
    """What the sessions that share their caches keep between calls, by its
    name in the modules."""

    chain: Chain
    plans: list[tuple[Plan, Memory]] = field(default_factory=list)
    rows: dict[str, Resident] = field(default_factory=dict)  # the caches in XMEM
    host: dict[str, torch.Tensor] = field(default_factory=dict)  # what the host keeps
    #: Before the first call: a buffer's contents from capture, an input's as first given.
    initial: dict[str, torch.Tensor] = field(default_factory=dict)
    whole: bool = True  # no call ended early once a step had begun to write a cache
    turn: _Executor | None = None  # the plan whose table IDs the caches have

    def restart(self) -> None:
        self.chain = Chain(ElementFormat.FP32)
        self.rows, self.host, self.whole, self.turn = {}, {}, True, None


@dataclass(frozen=True)
class _Before:
    """What a call that is refused gives back: the state it started from."""

    initial: dict[str, torch.Tensor]
    host: dict[str, torch.Tensor]
    rows: dict[str, Resident]
    contents: dict[str, np.ndarray]  # of the caches the call replaces


class Session:
    """A plan run call after call: a decode loop, its caches in XMEM.

    Args:
        plan: The plan (one for every position).
        check: Hold each step to its kernel's golden (an append's: the cache as
            it was, but for the keys written).
        memory: ``plan``'s allocation (:func:`~ipu_compiler.allocate.allocate`'s
            by default).
        caches: A session of another plan whose caches and other state this
            one shares, matched by name, in the same DRAM rows, nothing copied:
            the same module for another number of tokens (a prompt, then one
            token a call), or another module planned for them
            (``plan(graph, caches=...)``: an action expert that reads its
            prefix's caches). Both sessions go on, in any order: each call
            reads what the last one of either left.

    Raises:
        ValueError: The two plans share nothing, or keep something of one name
            in another shape, in other rows or orders; one takes for its own
            what the other keeps; or one's rows are not free in the other's.
    """

    def __init__(
        self,
        plan: Plan,
        *,
        check: bool = True,
        memory: Memory | None = None,
        caches: Session | None = None,
    ) -> None:
        self.plan = plan
        self._ex = _Executor(plan, check, memory)
        self._state: _State = _State(self._ex.chain) if caches is None else caches._state
        self._ex.chain = self._state.chain
        self._names = plan.states()  # by its name in the module: its value
        self._cached = {n for n, (_, at) in plan.kept().items() if at is not None}
        if caches is not None:
            for other, theirs in self._state.plans:
                _check_shared(plan, self.memory, other, theirs)
            known = {name for other, _ in self._state.plans for name in other.kept()}
            if not known & self._names.keys():
                raise ValueError(
                    f"the two plans share nothing: this one keeps {sorted(self._names)}, "
                    f"the other {sorted(known)}{PLAN_WITH}"
                )
        self._state.plans.append((plan, self.memory))
        for name, value in self._names.items():
            if value in plan.graph.initial:
                contents = torch.from_numpy(plan.graph.initial[value].copy())
                self._state.initial.setdefault(name, contents)

    def _usable(self) -> None:
        if not self._state.whole:
            raise ValueError(
                "an earlier call ended before its last step: the caches are part written; "
                "reset() starts again"
            )

    @property
    def memory(self) -> Memory:
        """Where everything is, in every call."""
        return self._ex.memory

    def run(
        self,
        inputs: Sequence[torch.Tensor | None],
        progress: Callable[[str], None] | None = None,
    ) -> Run:
        """One call of the module.

        Args:
            inputs: The module's own inputs, in order. One kept from call to
                call (a cache it writes, or shares) is given on the first call
                and then ``None``: it is what the last call left (given again,
                it is replaced).
            progress: Called with a line after each step.

        Raises:
            ValueError: An input is missing, not of the captured shape,
                floating where an integer or a mask was captured, or bool
                where no mask was (or the other way round); a position is
                not one the caches have; or an earlier call ended early, a
                step not halting or failing once a cache was being written
                (:meth:`reset` starts again); or a value a kernel reads is not
                finite. An error before a step writes a cache changes nothing.
        """
        self._usable()
        state, ex = self._state, self._ex
        given = self._given(inputs)
        first = {n: given.pop(v) for n, v in self._names.items() if v in given}
        held = {**state.initial, **state.host, **first}
        ex.chain = state.chain
        ex.begin(given | {v: held[n] for n, v in self._names.items() if n not in self._cached})
        replaced = {n: state.chain.read(state.rows[n]) for n in first if n in state.rows}
        before = _Before(dict(state.initial), dict(state.host), dict(state.rows), replaced)
        try:
            return self._finish(first, progress)
        except BaseException:
            if ex.wrote_cache:
                state.whole = False
            else:
                self._undo(before)
            raise

    def _finish(
        self, first: Mapping[str, torch.Tensor], progress: Callable[[str], None] | None
    ) -> Run:
        """The call :meth:`run` has checked and begun; ``first``: what the
        caller gave of the values that are kept."""
        state, ex = self._state, self._ex
        for name, tensor in first.items():
            state.initial.setdefault(name, tensor.clone())
        self._take_turn()
        for name in self._names:
            if name in self._cached and (name in first or name not in state.rows):
                contents = first.get(name, state.initial[name])
                state.rows[name] = ex.keep(self._names[name], contents)
            elif name in first:
                state.host[name] = first[name].clone()
        ex.note_shared()
        run = _call(ex, progress)
        if len(run.steps) != len(self.plan.steps) or (run.steps and not run.steps[-1].halted):
            state.whole = False
            return run
        for name, value in self._names.items():
            new = self.plan.graph.mutated.get(value)
            if new is not None and name not in self._cached:
                state.host[name] = ex.value(new).clone()
                run.mutated[value] = state.host[name].numpy().copy()
        ex.release_results()
        return run

    def _undo(self, before: _Before) -> None:
        """Leave the state as it was ``before`` a call that wrote no cache."""
        state, ex = self._state, self._ex
        ex.release_results()
        for name in self._cached - before.rows.keys():
            rows = ex.buffers.pop(self.plan.placed[self._names[name]].buffer, None)
            if rows is not None:
                ex.chain.release(rows)
        for name, contents in before.contents.items():
            ex.chain.write(contents, at=before.rows[name])
        state.initial, state.host, state.rows = before.initial, before.host, before.rows

    def _take_turn(self) -> None:
        """The caches in XMEM as this plan has them: the held ones under its
        table IDs, those of the plan that ran before given up."""
        state, ex = self._state, self._ex
        if state.turn is ex:
            return
        for rows in state.rows.values():
            ex.chain.release(rows)
            ex.chain.hold(rows)
        ex.buffers = {}
        for name, rows in state.rows.items():
            if name in self._cached:
                ex.take(self._names[name], rows)
        state.turn = ex

    def _given(self, inputs: Sequence[torch.Tensor | None]) -> dict[str, torch.Tensor]:
        """``inputs`` by name, checked, without those left where they are."""
        graph, kept = self.plan.graph, {v: n for n, v in self._names.items()}
        if len(inputs) != len(graph.inputs):
            raise ValueError(f"{len(inputs)} inputs given; the module takes {graph.inputs}")
        given = {}
        for name, tensor in zip(graph.inputs, inputs, strict=True):
            if tensor is None:
                if name not in kept:
                    raise ValueError(f"input {name} is None: only one the module writes may be")
                if kept[name] not in self._state.initial:
                    raise ValueError(f"input {name} is None, and no call has given it yet")
                continue
            if tuple(tensor.shape) != graph.values[name].shape:
                raise ValueError(
                    f"input {name} has the shape {list(tensor.shape)}; the plan is for "
                    f"{list(graph.values[name].shape)}"
                )
            dtype = graph.values[name].dtype
            # int() would take position 3.7 for 3, and write there; a mask of 0 and 2
            # is no bool mask, and a bool where a number was captured is a mask
            if (tensor.dtype == torch.bool) != (dtype == torch.bool) or (
                tensor.is_floating_point() and not dtype.is_floating_point
            ):
                raise ValueError(f"input {name} is {tensor.dtype}; the plan is for {dtype}")
            given[name] = tensor.detach()
        return given

    def state(self, name: str) -> torch.Tensor:
        """What is kept from call to call as the last call left it, read back:
        an input by its name, a buffer by its name in the module.

        Raises:
            KeyError: The plan keeps nothing of that name.
            ValueError: No call has given it yet.
        """
        name = next((n for n, v in self._names.items() if v == name), name)
        if name not in self._names:
            raise KeyError(f"{name}: the plan keeps {sorted(self._names)}")
        state, value = self._state, self._names[name]
        if name in state.rows:
            found = self._ex.contents(value, state.chain.read(state.rows[name]))
        elif name in state.host:
            found = state.host[name].clone()
        elif name in state.initial:
            found = state.initial[name].clone()
        else:
            raise ValueError(f"{name} has no contents: no call has given it yet")
        return found.to(self.plan.graph.values[value].dtype)

    def reset(self) -> None:
        """Return to the contents before the first call: a buffer's from
        capture, an input's as first given; for every session that shares them."""
        self._state.restart()


#: What makes a plan read another's caches in place.
PLAN_WITH = "; plan this module for the other's caches: plan(graph, caches=the other plan)"


def _check_shared(mine: Plan, memory: Memory, other: Plan, theirs: Memory) -> None:
    """The two plans keep what they share in the same rows, and each leaves
    the other's caches alone."""
    here, there = mine.kept(), other.kept()
    for who, plan, kept in (("this", mine, there), ("the other session's", other, here)):
        unplanned = _own(plan) & kept.keys()
        if unplanned:
            raise ValueError(f"{who} plan reads {sorted(unplanned)} as its own{PLAN_WITH}")
    homes = {n: memory.base[at.buffer] for n, (_, at) in here.items() if at is not None}
    others = {n: theirs.base[at.buffer] for n, (_, at) in there.items() if at is not None}
    for name in here.keys() & there.keys():
        (shape, at), (was_shape, was) = here[name], there[name]
        if was_shape != shape:
            raise ValueError(
                f"{name} is {list(was_shape)} in the other session, {list(shape)} in this plan"
            )
        if (at is None) != (was is None):
            raise ValueError(f"{name} stays in XMEM in one of the two plans only")
        if at is None or was is None:
            continue
        if homes[name] != others[name] or not storage.same(at.storage, was.storage):
            raise ValueError(
                f"{name} is at row {others[name]} in the other session, at row {homes[name]} "
                f"in this plan, or its rows are in another order{PLAN_WITH}"
            )
    _check_apart(mine, memory, other, theirs)


def _check_apart(mine: Plan, memory: Memory, other: Plan, theirs: Memory) -> None:
    """No cache of one plan lies in rows of another cache, or of the other's work."""
    spans = {}
    for plan, held in ((mine, memory), (other, theirs)):
        for name, (_, at) in plan.kept().items():
            if at is not None:
                row = held.base[at.buffer]
                spans[name] = (row, row + plan.buffers[at.buffer])
    end, last = 0, ""
    for name, (start, stop) in sorted(spans.items(), key=lambda item: item[1]):
        if start < end:
            raise ValueError(f"the caches {last} and {name} take the same rows{PLAN_WITH}")
        end, last = stop, name
    lowest = min((start for start, _ in spans.values()), default=memory.capacity)
    if max(memory.working, theirs.working) > lowest:
        raise ValueError(
            f"the two plans' working rows end at {memory.working} and {theirs.working}, "
            f"past row {lowest}, where their caches start"
        )


def _names(plan: Plan) -> set[str]:
    """The inputs and buffers of the module, by name."""
    specs = plan.graph.program.graph_signature.input_specs
    return {s.target or s.arg.name for s in specs}


def _own(plan: Plan) -> set[str]:
    """The inputs and buffers it takes for its own: not those it keeps, nor
    those of the plans beside it, which it would have shared had it read them."""
    return _names(plan) - plan.kept().keys() - (plan.beside.known() if plan.beside else {}).keys()


def execute(
    plan: Plan,
    inputs: Sequence[torch.Tensor],
    *,
    check: bool = True,
    memory: Memory | None = None,
    progress: Callable[[str], None] | None = None,
) -> Run:
    """Run ``plan`` on ``inputs`` (the module's, in order) on the emulator:
    one call of a new :class:`Session`.

    Args:
        check: Hold each step to its kernel's golden.
        memory: ``plan``'s allocation (:func:`~ipu_compiler.allocate.allocate`'s
            by default).
        progress: Called with a line after each step.
    """
    session = Session(plan, check=check, memory=memory)
    run = session.run(inputs, progress)
    if session._state.whole:
        for name in plan.graph.mutated:
            if name not in run.mutated:
                run.mutated[name] = session.state(name).double().numpy()
    return run


def _call(ex: _Executor, progress: Callable[[str], None] | None) -> Run:
    """One call: every unit in order, then the outputs read back."""
    plan, run = ex.plan, Run([])
    retags = len(ex.chain.retags)
    for i, unit in enumerate(plan.units):
        if isinstance(unit, Step):
            done = ex.step(unit)
            run.steps.append(done)
            if progress is not None:
                status = "ok" if done.passed else "FAILED"
                progress(
                    f"step {unit.index:3d} {unit.kernel:22s} {done.cycles:9d} cycles  {status}"
                )
            if not done.halted:
                return run  # nothing it should have written is there
        elif isinstance(unit, HostOp):
            ex.host_op(unit)
        elif isinstance(unit, Elided):
            ex.elided(unit)
        ex.release(i)
    # copies: an output may be a constant of the plan, or a view of an input
    run.outputs = [ex.value(name).numpy().copy() for name in plan.graph.outputs]
    run.host_writes = ex.host_writes
    run.retags = len(ex.chain.retags) - retags
    return run
