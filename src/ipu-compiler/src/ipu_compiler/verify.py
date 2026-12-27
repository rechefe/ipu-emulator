"""Checks between the planner's passes: what each pass promises its successor.

A pass that breaks its contract otherwise shows only as a wrong number at the
end, or not at all. Each ``check_*`` raises :class:`VerifyError`, naming the
pass and the first violation; :func:`ipu_compiler.planner.plan` calls them
after the pass they follow (``verify=True``, the default).

=============  ====================================================
after          what holds
=============  ====================================================
legalize,      every value read has a producer, is an input or has
fold_constants data; node outputs are unique; the graph's outputs
               exist; every value has a shape
select         claims name existing nodes, are disjoint, and agree
               with ``covered``; no refused anchor is covered; a claim's
               variants read and write the same values
assign         each claim runs exactly one of its own variants
relayout       a claim runs its assigned variant, each input a value of
               the graph: the one it was or a conversion of that value; each conversion reads
               the value its node does and writes the node's result
lowering       a step's edges are its match's bindings, each of the
               kind its value's place and rows call for; units are in
               an order that produces before it reads; every buffer
               has one producer; a cache is written by one step and
               read by none before it, at a position the host has
               before any step runs
=============  ====================================================
"""

from __future__ import annotations

from typing import NoReturn, get_args

import numpy as np

from ipu_compiler import relayout, storage
from ipu_compiler.capture import Graph
from ipu_compiler.patterns import Binding
from ipu_compiler.selection import Claim, Selection, Variant
from ipu_compiler.units import SEAMS, Edge, EdgeKind, Elided, HostOp, Placed, Plan, Step

#: The edge kinds a plan's edges may have (:data:`ipu_compiler.units.EdgeKind`).
EDGE_KINDS = frozenset(get_args(EdgeKind))

__all__ = [
    "VerifyError", "check_graph", "check_layout", "check_plan", "check_relayouts",
    "check_selection",
]  # fmt: skip


class VerifyError(Exception):
    """A pass left something its successor relies on broken."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"after {stage}: {message}")
        self.stage = stage


def check_graph(graph: Graph, stage: str) -> None:
    """``graph`` is well formed (see the module docstring)."""
    for name in graph.inputs:
        if name not in graph.values or graph.values[name].kind != "input":
            raise VerifyError(stage, f"graph input {name} is not an input value")
    _check_values(graph, stage)
    known = {n for n, v in graph.values.items() if v.kind != "node"}
    for name in graph.results:
        if name not in known | {n.out for n in graph.nodes}:
            raise VerifyError(stage, f"graph result {name} does not exist")
    for name in graph.mutated:
        if name not in graph.given:
            raise VerifyError(stage, f"mutated {name} is no input")
    _check_nodes(graph, known, stage)


def _check_values(graph: Graph, stage: str) -> None:
    """Every value has a shape, every constant data, every input a giver."""
    for name, value in graph.values.items():
        if not isinstance(value.shape, tuple):
            raise VerifyError(stage, f"value {name} has no shape")
        if value.kind in ("param", "const") and value.data is None:
            raise VerifyError(stage, f"{value.kind} {name} has no data")
        if value.kind == "input" and name not in graph.given:
            raise VerifyError(stage, f"{name} is an input no caller gives and no state starts")


def _check_nodes(graph: Graph, known: set[str], stage: str) -> None:
    """Every node reads values that exist already and makes a new one."""
    produced: set[str] = set()
    for node in graph.nodes:
        for arg in node.reads:
            if arg not in graph.values:
                raise VerifyError(stage, f"{node.name} reads {arg}, which is no value of the graph")
            if arg not in known | produced:
                raise VerifyError(stage, f"{node.name} reads {arg} before anything produces it")
        if node.out in known | produced:
            raise VerifyError(stage, f"{node.name}: the value {node.out} is produced twice")
        if node.out not in graph.values or graph.values[node.out].kind != "node":
            raise VerifyError(stage, f"{node.name}: its result {node.out} is not a node value")
        produced.add(node.out)


def check_selection(graph: Graph, selection: Selection, stage: str = "select") -> None:
    """The claims partition part of the graph, and ``covered`` says so."""
    position = {n.name: i for i, n in enumerate(graph.nodes)}
    seen: dict[str, str] = {}
    for last, claim in selection.claims.items():
        if claim.last != last or not claim.nodes or not claim.variants:
            raise VerifyError(stage, f"claim {last} is malformed (its last node, nodes, variants)")
        for name in claim.nodes:
            if name not in position:
                raise VerifyError(stage, f"claim {last} covers {name}, which is no node")
            if name in seen:
                raise VerifyError(stage, f"{name} is in two claims: {seen[name]} and {last}")
            seen[name] = last
        if max(claim.nodes, key=position.__getitem__) != last:
            raise VerifyError(stage, f"claim {last} is not its last node's")
    if seen != selection.covered:
        wrong = sorted(set(seen) ^ set(selection.covered))
        wrong += sorted(
            n for n in seen.keys() & selection.covered.keys() if seen[n] != selection.covered[n]
        )
        raise VerifyError(stage, f"covered disagrees with the claims at {wrong[:5]}")
    for name in selection.refused:
        if name not in position or name in selection.covered:
            raise VerifyError(stage, f"refused anchor {name} is no node, or is covered")
    _check_claims(graph, selection, stage)


def _check_claims(graph: Graph, selection: Selection, stage: str) -> None:
    for claim in selection.claims.values():
        _check_claim(graph, claim, stage)


def _check_claim(graph: Graph, claim: Claim, stage: str) -> None:
    """Every variant covers the claim's nodes and reads and writes the same
    values, and a value made inside the claim that no variant writes out is
    read inside it only (no unit makes it)."""
    nodes = set(claim.nodes)
    for v in claim.variants:
        if set(v.match.nodes) != nodes:
            raise VerifyError(stage, f"claim {claim.last}: {v.kernel} covers other nodes")
    first = claim.variants[0]
    for v in claim.variants[1:]:
        for side in ("inputs", "outputs"):
            if _bound(getattr(v.match, side)) != _bound(getattr(first.match, side)):
                raise VerifyError(
                    stage,
                    f"claim {claim.last}: {v.kernel} and {first.kernel} bind different {side}",
                )
    written = _bound(first.match.outputs)
    for name in claim.nodes:
        out = graph.node(name).out
        if out in written:
            continue
        outside = [u.name for u in graph.users(out) if u.name not in nodes]
        if outside or graph.is_result(out):
            raise VerifyError(
                stage,
                f"claim {claim.last}: {out} is made inside it, written by no variant, "
                f"and read outside it ({(outside or ['the caller'])[0]})",
            )


def _bound(bindings: tuple[Binding, ...]) -> set[str]:
    """The graph values ``bindings`` name (not the constants a pattern makes)."""
    return {b.value for b in bindings if b.value is not None}


def check_layout(selection: Selection, chosen: dict[str, Variant], stage: str = "assign") -> None:
    """Each claim runs exactly one of its own variants."""
    if set(chosen) != set(selection.claims):
        missing = sorted(set(selection.claims) ^ set(chosen))
        raise VerifyError(stage, f"claims and chosen variants differ at {missing[:5]}")
    for last, variant in chosen.items():
        if not any(variant is v for v in selection.claims[last].variants):
            raise VerifyError(stage, f"claim {last} runs a variant that is none of its own")


def check_relayouts(
    graph: Graph,
    assigned: dict[str, Variant],
    chosen: dict[str, Variant],
    stage: str = "relayout",
) -> None:
    """The steps added convert the values their readers read, and nothing
    else of the assignment changed (see the module docstring)."""
    if not set(assigned) <= set(chosen):
        raise VerifyError(stage, f"claims lost: {sorted(set(assigned) - set(chosen))[:5]}")
    converted: dict[str | None, str] = {}  # a conversion's result -> the value it converts
    for name in set(chosen) - set(assigned):
        node, match = graph.node(name), chosen[name].match
        if node.op != "ipu.relayout.default" or match.nodes != (name,):
            raise VerifyError(stage, f"{name} is a new claim that is no conversion")
        if [b.value for b in match.inputs] != [node.args[0]]:
            raise VerifyError(stage, f"{name} converts another value than its node reads")
        if [b.value for b in match.outputs] != [node.out]:
            raise VerifyError(stage, f"{name} writes another value than its node makes")
        _check_moves(graph, name, chosen[name], stage)
        target = node.target
        copied = target.value if isinstance(target, relayout.Replay) else node.args[0]
        converted[node.out] = copied
    for last, was in assigned.items():
        run = chosen[last]
        same = (run.case, run.match.nodes, run.match.outputs)
        if same != (was.case, was.match.nodes, was.match.outputs):
            raise VerifyError(stage, f"claim {last} runs another variant than assigned")
        _check_reader(graph, last, run, was, converted, stage)


def _check_reader(  # noqa: PLR0913 -- a claim before and after, and what it is held to
    graph: Graph,
    last: str,
    run: Variant,
    was: Variant,
    converted: dict[str | None, str],
    stage: str,
) -> None:
    """Each input of ``run`` is a value of ``graph``: ``was``'s, or a conversion of it."""
    for b, a in zip(run.match.inputs, was.match.inputs, strict=True):
        if b.value is not None and b.value not in graph.values:
            raise VerifyError(
                stage, f"claim {last}: {b.tensor} reads {b.value}, which is no value of the graph"
            )
        source = b.value
        while source in converted:  # one conversion may read another's result
            source = converted[source]
        if source != a.value or b.tensor != a.tensor:
            raise VerifyError(stage, f"claim {last}: {a.tensor} reads {b.value}, not {a.value}")
        if b.view is not a.view or b.const is not a.const:
            raise VerifyError(stage, f"claim {last}: {a.tensor} is read by another view")


def _check_moves(graph: Graph, name: str, run: Variant, stage: str) -> None:
    """A copy of part of its rows or lanes, done by its parameters on the rows
    it reads, gives the rows it says it writes (its two views alone never look at them)."""
    if run.match.op not in relayout.PICKS:
        return
    (x,), (y,) = run.match.inputs, run.match.outputs
    have, wanted = (b.stored(graph, run.case) for b in (x, y))
    target = graph.node(name).target
    if isinstance(target, relayout.Replay):  # the rows it writes, as elements of its source
        wanted = np.concatenate([[0], storage.elements(graph, target.path)])[wanted]
    if not storage.same(relayout.picked(run.match.op, run.case.params, have), wanted):
        raise VerifyError(stage, f"{name}: its parameters do not make the rows it writes")


def check_plan(plan: Plan, stage: str = "lowering") -> None:
    """The units, their edges and the buffers agree (see the module docstring)."""
    check_graph(plan.graph, stage)
    _PlanCheck(plan, stage).run()


class _PlanCheck:
    """One walk over a plan's units in order, tracking what is produced."""

    def __init__(self, plan: Plan, stage: str) -> None:
        self.plan, self.stage, self.graph = plan, stage, plan.graph
        self.defined = {n for n, v in self.graph.values.items() if v.kind != "node"}
        self.written: dict[str, str] = {}  # buffer -> the unit that writes it

    def fail(self, message: str) -> NoReturn:
        raise VerifyError(self.stage, message)

    def run(self) -> None:
        plan = self.plan
        self.placements()
        for i, unit in enumerate(plan.units):
            if isinstance(unit, Step):
                self.step(i, unit)
            elif isinstance(unit, HostOp):
                self.host(i, unit)
            elif isinstance(unit, Elided):
                self.elided(i, unit)
            else:
                self.fail(f"unit {i} is a {type(unit).__name__}, no kind of unit")
        self.caches()
        for buffer in plan.buffers:
            if buffer not in self.written and buffer not in self.shared():
                self.fail(f"buffer {buffer} has no unit that writes it")
        for name in self.graph.results:
            if name not in self.defined:
                self.fail(f"graph result {name} is produced by no unit")

    def caches(self) -> None:
        """Each persistent buffer is a cache of the module's, written in place
        by the one step whose result is the cache's new value, or another
        plan's, in that plan's rows, which no step writes."""
        plan, graph = self.plan, self.graph
        written = {b.over: (s, b) for s in plan.steps for b in s.match.outputs if b.over}
        shared = self.shared()
        self.shared_rows(shared)
        if set(written) != {v for b, v in plan.persistent.items() if b not in shared}:
            self.fail(f"the caches {sorted(plan.persistent.values())} are not what steps write")
        for buffer, cache in plan.persistent.items():
            if buffer in shared:
                continue
            step, b = written[cache]
            if cache not in graph.given or graph.mutated.get(cache) != b.value:
                self.fail(f"{buffer}: {b.value} is not the new value of the module's {cache}")
            at, new = plan.placed.get(cache), plan.placed.get(b.value or "")
            if at is None or new is None or (at.buffer, new.buffer) != (buffer, buffer):
                self.fail(f"{buffer}: {cache} and its new value are not both there")
            if at.first_row or not storage.same(at.storage, new.storage):
                self.fail(f"{buffer}: {cache} and its new value are not in the same rows")
            others = [u.name for u in graph.users(cache) if u.name not in step.match.nodes]
            if others or graph.is_result(cache):
                self.fail(f"{buffer}: {cache} is read besides its update: {others}")

    def shared(self) -> dict[str, np.ndarray]:
        """The caches of another plan it reads: the rows each is in, by buffer."""
        held = self.graph.shared
        found = {b: held.get(v) for b, v in self.plan.persistent.items()}
        return {b: rows for b, rows in found.items() if rows is not None}

    def shared_rows(self, shared: dict[str, np.ndarray]) -> None:
        for buffer, rows in shared.items():
            at = self.plan.placed.get(self.plan.persistent[buffer])
            if buffer in self.written or at is None or at.buffer != buffer or at.first_row:
                self.fail(f"{buffer}: another plan's cache is written, or is not there")
            if not storage.same(at.storage, rows):
                self.fail(f"{buffer} is not in the rows the other plan keeps it in")

    def position(self, who: str, value: str) -> None:
        """A position comes from integers the host has: no step computes it."""
        self.read(who, value)
        if value in self.plan.placed:
            self.fail(f"{who}: its position {value} is a step's result")
        node = self.graph.producer(value)
        for read in node.reads if node is not None else ():
            self.position(who, read)

    def placements(self) -> None:
        for name, at in self.plan.placed.items():
            if at.buffer not in self.plan.buffers:
                self.fail(f"{name} is placed in {at.buffer}, which is no buffer")
            if at.first_row < 0 or at.first_row + at.rows > self.plan.buffers[at.buffer]:
                self.fail(f"{name} takes rows past the end of {at.buffer}")

    def read(self, who: str, value: str) -> None:
        if value not in self.defined:
            self.fail(f"{who} reads {value} before it is produced")

    def edges(self, who: str, edges: list[Edge]) -> None:
        for e in edges:
            if e.kind not in EDGE_KINDS:
                self.fail(f"{who} reads {e.tensor} by an unknown edge kind {e.kind!r}")
            if e.seam != (e.kind in SEAMS):
                self.fail(f"{who}: the {e.kind} edge {e.tensor} disagrees with SEAMS")
            if e.value is None:
                if e.kind != "constant":
                    self.fail(f"{who}: the {e.kind} edge {e.tensor} has no value")
                continue
            self.edge_value(who, e, e.value)

    def edge_value(self, who: str, e: Edge, value: str) -> None:
        plan = self.plan
        if value not in self.graph.values:
            self.fail(f"{who}: edge {e.tensor} reads {value}, which is no value")
        self.read(who, value)
        if e.kind in ("resident", "repack", "readback", "pinned") and value not in plan.placed:
            self.fail(f"{who}: the {e.kind} edge {e.tensor} reads {value}, placed nowhere")
        if e.kind == "resident" and value in plan.placed and plan.placed[value].first_row:
            self.fail(f"{who}: {e.tensor} reads {value} in place past its buffer's first row")
        held = value in plan.host_values  # an alias the host holds of an input or a weight
        if e.kind == "constant" and self.graph.values[value].data is None and not held:
            self.fail(f"{who}: the constant edge {e.tensor} ({value}) has no data")
        if e.kind == "model_input" and self.graph.values[value].kind != "input" and not held:
            self.fail(f"{who}: the model_input edge {e.tensor} ({value}) is no input")
        if e.kind == "host_compute" and not held:
            self.fail(f"{who}: the host_compute edge {e.tensor} reads {value}, no host value")

    def step(self, i: int, unit: Step) -> None:
        who = f"unit {i} (step {unit.index}, {unit.kernel})"
        if unit.index != sum(isinstance(u, type(unit)) for u in self.plan.units[:i]):
            self.fail(f"{who}: step indices are not in order")
        self.edges(who, unit.inputs)
        bound = [(b.tensor, b.value) for b in unit.match.inputs]
        if [(e.tensor, e.value) for e in unit.inputs] != bound:
            self.fail(f"{who}: its edges are not its match's inputs {bound}")
        for e, b in zip(unit.inputs, unit.match.inputs, strict=True):
            self.layout(who, unit, e, b)
        for name, position in unit.match.runtime.items():
            self.position(f"{who}'s {name}", position.value)
        by_tensor = {b.tensor: b for b in unit.match.outputs}
        if set(unit.outputs) != set(by_tensor):
            self.fail(f"{who}: its outputs are not its match's {sorted(by_tensor)}")
        for tensor, at in unit.outputs.items():
            self.output(who, unit, by_tensor[tensor], at)

    def layout(self, who: str, unit: Step, e: Edge, b: Binding) -> None:
        """Edge ``e`` has the kind the rows call for: ``resident`` (``pinned``
        where the kernel pins the tensor) iff they are as the kernel reads them."""
        at = None if e.value is None else self.plan.placed.get(e.value)
        wanted = None if at is None else b.stored(self.graph, unit.case)
        rows = b.row_count(unit.case) if wanted is None else wanted.shape[0]
        if e.rows != rows:
            self.fail(f"{who}: {e.tensor} takes {rows} rows, its edge says {e.rows}")
        if at is None or wanted is None:
            return
        in_place = at.first_row == 0 and storage.same(at.storage, wanted)
        pinned = e.tensor in unit.case.pins
        due = "repack" if not in_place else "pinned" if pinned else "resident"
        if e.kind != due:
            self.fail(f"{who}: the {e.kind} edge {e.tensor} ({e.value}) should be {due}")

    def output(self, who: str, unit: Step, b: Binding, at: Placed) -> None:
        """Output ``b`` is alone in its buffer, in the rows its kernel writes."""
        assert b.value is not None  # a kernel's output is a graph value
        if self.plan.placed.get(b.value) is not at:
            self.fail(f"{who}: output {b.tensor} is not where plan.placed says")
        if at.first_row:
            self.fail(f"{who}: output {b.tensor} starts past its buffer's first row")
        if not storage.same(at.storage, b.stored(self.graph, unit.case)):
            self.fail(f"{who}: output {b.tensor} is not placed in the rows its kernel writes")
        if at.buffer in self.written:
            self.fail(f"{who} writes {at.buffer}, which {self.written[at.buffer]} wrote")
        self.written[at.buffer] = who
        self.defined.add(b.value)

    def host(self, i: int, unit: HostOp) -> None:
        who = f"unit {i} (host {unit.node.name})"
        self.edges(who, unit.inputs)
        for arg in unit.node.reads:
            self.read(who, arg)
        held = [arg for arg in unit.node.reads if arg in self.plan.placed]
        if [e.value for e in unit.inputs] != held:  # lifetimes read the edges
            self.fail(f"{who}: its edges are not the placed values it reads, {held}")
        self.defined.add(unit.node.out)

    def elided(self, i: int, unit: Elided) -> None:
        who = f"unit {i} (elided {unit.node.name})"
        self.read(who, unit.source)
        source, at = (self.plan.placed.get(v) for v in (unit.source, unit.node.out))
        if (unit.on == "ipu") != (source is not None):
            self.fail(f"{who}: is on the {unit.on}, but its source {unit.source} is not")
        if (source is None) != (at is None):
            self.fail(f"{who}: its result is not placed as its source {unit.source} is")
        if source is not None and at is not None:
            self.alias(who, unit, source, at)
        self.defined.add(unit.node.out)

    def alias(self, who: str, unit: Elided, source: Placed, at: Placed) -> None:
        """The result's rows are those the index op takes of its source's."""
        found = storage.through(self.graph, unit.node, source.storage)
        if found is None:
            self.fail(f"{who}: the op moves data")
        first, own = found
        due = (source.buffer, source.first_row + first)
        if (at.buffer, at.first_row) != due or not storage.same(at.storage, own):
            self.fail(f"{who}: its result is not the rows the op takes of {unit.source}")
        if (unit.first_row, unit.rows) != (at.first_row, at.rows):
            self.fail(f"{who}: its rows are not where plan.placed says")
