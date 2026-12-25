"""Cover a graph with kernels: the order, the hand-overs and the seams.

:func:`plan` turns a captured :class:`~ipu_compiler.capture.Graph` into a
:class:`Plan`, an ordered list of units:

* :class:`Step`: one kernel invocation (a pattern the registry routes);
* :class:`Elided`: an index-only op (view, reshape, select, ...) that moves
  no data: its result is rows of its input, in place (no kernel, no copy);
* :class:`HostOp`: work done outside the IPU's programs, for one of the
  reasons :data:`HostKind` names: no pattern is anchored at its op, the
  patterns reject its shapes, the registry refuses every candidate, it is
  an index-only op that moves data, or it prepares inputs from the position a
  cache is written at.

Every kernel input is an :class:`Edge` of one kind:

``resident``      rows a step (or an alias of them from its first row) left in
                  XMEM, read in place
``constant``      a weight, a bias, or a constant the pattern makes (written once)
``model_input``   the caller's input, written by the host
``host_compute``  SEAM: a value the host computed between steps
``repack``        SEAM: a step's rows in an order no kernel converts to the reader's,
                  or an alias of them past their buffer's first row (a table
                  starts at its buffer's first bank): read back, rearranged
                  and written by the host
``readback``      SEAM (a host op's input): a step's rows read back to the host
``pinned``        SEAM: a step's rows read by a kernel whose kernel.toml pins
                  that input to a fixed row: the host copies them there

A cache the module writes in place (:attr:`~ipu_compiler.units.Plan.persistent`)
is one buffer from call to call: a step writes the call's keys into it, at a
position given at run time (:mod:`ipu_compiler.positions`).

Two inputs of a step may be the same rows (``x`` and the residual ``r``: one
value, or a value and its alias): both are read in place.

The passes, in order (:func:`plan`):

0. :func:`fold_constants`: what reads no input is evaluated at compile time
   (a weight computed from parameters, ``weight_norm``'s, is one before the
   rules look at it);
1. :func:`~ipu_compiler.rewrite.legalize`: ops the kernels take in several
   programs (attention) split into one op a program; a Linear split by the
   feature blocks its readers take;
2. :func:`~ipu_compiler.selection.select`: which nodes each step covers;
3. :func:`~ipu_compiler.layout.assign`: which kernel variant runs each step,
   over the whole graph (so a step's layout is chosen for its readers too);
4. :func:`~ipu_compiler.relayout.insert`: a kernel step where a reader takes a
   value's rows in another order and a kernel converts them;
5. lowering (here): the units in order, every value placed in a buffer,
   every kernel input's edge kind.

:func:`ipu_compiler.allocate.allocate` then gives every buffer its rows.
Layouts are decided by :mod:`ipu_compiler.storage` on index tensors, from the
kernels' own pack transforms.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import torch

from ipu_compiler import storage
from ipu_compiler.bound import Bound, options
from ipu_compiler.caches import shared
from ipu_compiler.capture import Graph, Kind, Node, as_data
from ipu_compiler.host import host_eval, random
from ipu_compiler.layout import Prices, Runtimes, choose
from ipu_compiler.memory import Hardware, bank_scan, own_banks
from ipu_compiler.patterns import Binding
from ipu_compiler.relayout import Relayouts, insert
from ipu_compiler.rewrite import legalize
from ipu_compiler.selection import Selection, Variant, select
from ipu_compiler.storage import ALIAS_OPS
from ipu_compiler.units import (
    Choice,
    Edge,
    Elided,
    HostKind,
    HostOp,
    Placed,
    Plan,
    Step,
    Unit,
)  # fmt: skip
from ipu_compiler.verify import (
    check_graph,
    check_layout,
    check_plan,
    check_relayouts,
    check_selection,
)
from ipu_harness.params import CasePlan
from ipu_harness.registry import Registry, default_registry

__all__ = ["Edge", "Elided", "Plan", "plan"]


class _Lowering:
    """Lowering: the claims, each run by its chosen variant, as units in graph
    order, every value placed in a buffer (see the module docstring)."""

    def __init__(
        self, graph: Graph, selection: Selection, chosen: dict[str, Variant], prices: Prices
    ) -> None:
        self.prices = prices
        self.graph, self.selection, self.chosen = graph, selection, chosen
        self.units: list[Unit] = []
        self.placed: dict[str, Placed] = {}  # value -> where it is
        self.buffers: dict[str, int] = {}  # buffer -> rows
        self.producer: dict[str, str] = {}  # value -> "step i" / "host" / ...
        self.host: set[str] = set()  # values the host holds
        self.origin: dict[str, Kind] = {}  # a host alias -> its source's kind (input, param)
        self.persistent: dict[str, str] = {}  # a buffer kept from call to call -> its cache
        self._held: storage.Held = {}  # the storages placed, equal ones once
        self._caches()

    def _caches(self) -> None:
        """Place each cache a step writes into, in the rows that step keeps it
        in, the caches in the module's order; then those of another plan it
        only reads, in the rows that plan keeps them in."""
        written = {b.over: (b, v.case) for v in self.chosen.values() for b in v.match.outputs}
        for cache in self.graph.mutated:
            if cache in written:
                b, case = written[cache]
                self._cache(cache, b.stored(self.graph, case))
        for cache, held in self.graph.shared.items():
            if held is not None and self.graph.users(cache):
                self._cache(cache, held)

    def _cache(self, cache: str, rows: np.ndarray) -> None:
        rows = storage.once(self._held, rows)
        buffer = f"cache.{cache}"
        self.placed[cache] = Placed(buffer, 0, rows)
        self.buffers[buffer] = rows.shape[0]
        self.persistent[buffer] = cache

    # --- the walk ------------------------------------------------------------------------

    def walk(self) -> None:
        for node in self.graph.nodes:
            if node.name in self.chosen:
                self._step(node.name)
            elif node.name in self.selection.covered:
                continue
            elif node.op in ALIAS_OPS:
                self._alias(node)
            else:
                kind, reason = self.selection.refused.get(
                    node.name, ("no_pattern", f"no kernel pattern for {node.op}")
                )
                self._host(node, reason, kind)

    def _source(self, value: str) -> str:
        kind = self.graph.values[value].kind
        if kind == "node":
            return self.producer.get(value, "host")
        return {"input": "input", "param": "param", "const": "param"}[kind]

    def _edge(self, binding: Binding, case: CasePlan) -> Edge:
        value = binding.value
        # Only a placed value's rows are compared; of the others the count will do.
        placed = None if value is None else self.placed.get(value)
        wanted = None if placed is None else binding.stored(self.graph, case)
        rows = binding.row_count(case) if wanted is None else int(wanted.shape[0])
        if value is None:
            return Edge(binding.tensor, None, "constant", "made", rows)
        kind = self.graph.values[value].kind
        if placed is not None:
            if placed.first_row == 0 and storage.same(placed.storage, wanted):
                return Edge(binding.tensor, value, "resident", self._source(value), rows)
            return Edge(binding.tensor, value, "repack", self._source(value), rows)
        kind = self.origin.get(value, kind)
        if kind in ("param", "const"):
            return Edge(binding.tensor, value, "constant", "param", rows)
        if kind == "input":
            return Edge(binding.tensor, value, "model_input", "input", rows)
        return Edge(binding.tensor, value, "host_compute", "host", rows)

    def _step(self, last: str) -> None:
        variant = self.chosen[last]
        found, case = variant.match, variant.case
        index = len(self.steps())
        inputs = []
        for b in found.inputs:
            edge = self._edge(b, variant.case)
            if edge.kind == "resident" and b.tensor in case.pins:
                edge = replace(edge, kind="pinned")
            inputs.append(edge)
        outputs: dict[str, Placed] = {}
        for b in found.outputs:
            assert b.value is not None
            own = storage.once(self._held, b.stored(self.graph, variant.case))
            name = f"step{index}.{b.tensor}" if b.over is None else self.placed[b.over].buffer
            outputs[b.tensor] = Placed(name, 0, own)
            self.buffers[name] = own.shape[0]
            self.placed[b.value] = outputs[b.tensor]
            self.producer[b.value] = f"step {index}"
        others = tuple(v.kernel for v in self.selection.claims[last].variants if v.case is not case)
        assert variant.verdict.kernel is not None
        kernel = variant.verdict.kernel
        self.units.append(
            Step(
                index, found, kernel, case, inputs, outputs, others, variant.cycles, variant.cases,
                self._choices(last, case),
            )
        )  # fmt: skip

    def _choices(self, last: str, runs: CasePlan) -> tuple[Choice, ...]:
        """The claim's variants with their prices (none when it has one variant)."""
        return tuple(
            Choice(
                v.match, v.kernel, v.cases or (v.case,), v.cycles, rows, conversion, v.case is runs
            )
            for v, (rows, conversion) in zip(
                self.selection.claims[last].variants, self.prices.get(last, ()), strict=False
            )
        )

    def steps(self) -> list[Step]:
        return [u for u in self.units if isinstance(u, Step)]

    def _alias(self, node: Node) -> None:
        src = node.args[0]
        if src not in self.placed:
            self.host.add(node.out)
            self.origin[node.out] = self.origin.get(src, self.graph.values[src].kind)
            self.units.append(Elided(node, src, "host"))
            return
        at = self.placed[src]
        found = storage.through(self.graph, node, at.storage)
        if found is None:
            self._host(
                node,
                f"{node.op} moves data: its elements are not a block of {src}'s rows",
                "moves_data",
            )
            return
        first, own = found[0], storage.once(self._held, found[1])
        self.placed[node.out] = Placed(at.buffer, at.first_row + first, own)
        self.producer[node.out] = self.producer.get(src, "host")
        self.units.append(Elided(node, src, "ipu", at.first_row + first, int(own.shape[0])))

    def _host(self, node: Node, reason: str, kind: HostKind) -> None:
        edges = []
        for i, value in enumerate(node.reads):
            if value in self.placed:
                at = self.placed[value]
                edges.append(
                    Edge(str(i), value, "readback", self._source(value), at.rows, at.first_row)
                )
        self.host.add(node.out)
        self.units.append(HostOp(node, reason, edges, kind))


def fold_constants(graph: Graph) -> tuple[Graph, list[Node]]:
    """``graph`` with every node that reads no input evaluated once (on the
    host, at compile time) into a constant: the sinusoidal embedding's
    frequencies, a table built from ``arange``. A random op (``randn``) is never
    folded: it draws anew on every run. Returns the folded nodes too."""
    data: dict[str, torch.Tensor] = {
        n: torch.from_numpy(v.data) for n, v in graph.values.items() if v.data is not None
    }
    values = dict(graph.values)
    kept, folded = [], []
    for node in graph.nodes:
        foldable = not random(node) and not graph.is_result(node.out)
        if foldable and all(a in data for a in node.reads):
            data[node.out] = host_eval(node, data)
            v = values[node.out]
            values[node.out] = replace(v, kind="const", data=as_data(data[node.out]))
            folded.append(node)
        else:
            kept.append(node)
    return replace(graph, values=values, nodes=kept), folded


def _same_rows(other: Plan, mine: Plan) -> None:
    """What both plans keep stays where ``other`` keeps it."""
    theirs = other.known()
    for name, (_, at) in mine.kept().items():
        if name not in theirs:
            continue
        was = theirs[name][1]
        if (at is None) != (was is None):
            here, there = ("the host", "XMEM") if at is None else ("XMEM", "the host")
            why = mine.graph.mutated.get(mine.states()[name])
            reason = next((f": {u.reason}" for u in mine.host_ops if u.node.out == why), "")
            raise ValueError(
                f"{name} stays in {there} in the other plan, on {here} in this{reason}"
            )
        if at is not None and was is not None and not storage.same(at.storage, was.storage):
            raise ValueError(f"{name}: the two plans write it along different axes")


#: The weight of a step's DRAM time beside its time: of two kernels as fast
#: within it, the one that moves less.
DRAM_WEIGHT = 0.01


def _priced(lowered: Callable[[Runtimes | None], Plan], hw: Hardware, *, dram: bool) -> Plan:
    """The plan ``lowered`` makes, made again where the banks (:func:`_without_unfit`)
    or, with ``dram``, the DRAM time (:func:`_with_dram`) price its choices otherwise."""
    covered = lowered(None)
    if unfit := _without_unfit(covered, hw):
        covered = lowered(unfit)
    return lowered(_with_dram(covered, hw)) if dram else covered


def _without_unfit(covered: Plan, hw: Hardware) -> Runtimes:
    """The choices' cycles at each step whose kernel needs more banks than there
    are, and an infinite time for each that does; empty when every step fits
    (or has no other kernel that would)."""
    priced: dict[str, list[float | None]] = {}
    for step in covered.steps:
        if step.choices and own_banks(step.case, hw) > hw.banks:
            fits = [own_banks(c.spans[0], hw) <= hw.banks for c in step.choices]
            if any(fits):
                priced[_last(covered, step)] = [
                    c.predicted if fit else math.inf
                    for c, fit in zip(step.choices, fits, strict=True)
                ]
    return priced


def _last(covered: Plan, step: Step) -> str:
    """The claim ``step`` runs, as the layout names it: its last node."""
    order = {node.out: i for i, node in enumerate(covered.graph.nodes)}
    return max(step.match.nodes, key=order.__getitem__)


def _with_dram(covered: Plan, hw: Hardware) -> Runtimes:
    """What each choice of a step takes with its tables' DRAM rows counted, the
    steps around it as ``covered`` has them (:func:`ipu_compiler.bound.options`):
    the longer of its arithmetic and its DRAM time, and :data:`DRAM_WEIGHT` of
    the latter. A choice that does not fit the banks cannot run. An estimate:
    the plan these prices choose shares its banks in its own way."""
    priced: dict[str, list[float | None]] = {}
    for st in bank_scan(covered, hw):
        found = {id(o.choice): o.bound for o in options(st, hw)}
        if found:
            bounds = [found[id(c)] for c in st.step.choices]
            priced[_last(covered, st.step)] = [_time(b) for b in bounds]
    return priced


def _time(b: Bound) -> float | None:
    if b.step.errors:
        return math.inf
    return None if b.compute is None else b.cycles + DRAM_WEIGHT * b.memory


def plan(  # noqa: PLR0913 -- each an independent choice of the caller
    graph: Graph,
    *,
    registry: Registry | None = None,
    fmt: str = "fp32",
    verify: bool = True,
    cycles: bool = True,
    dram: bool = True,
    hw: Hardware | None = None,
    caches: Plan | None = None,
) -> Plan:
    """Cover ``graph`` with the registry's kernels, in ``fmt``: its constants
    folded (:func:`fold_constants`), then legalised. With ``verify`` each
    pass's result is checked (:mod:`ipu_compiler.verify`); without ``cycles``
    layout weighs host rows and preference only (:func:`~ipu_compiler.layout.assign`).
    ``hw``: the banks a hand-over's conversion must fit (the default hardware's).

    A kernel is chosen by its step's time with the DRAM rows its tables move
    counted (:func:`_with_dram`); without ``dram``, or without ``cycles``, that
    time is not counted.

    ``caches``: another plan (a prompt's) whose caches this module goes on
    with, matched by name, an input's or a buffer's. The plan reads and writes
    them in that plan's rows, for a :class:`~ipu_compiler.execute.Session`
    beside that plan's.

    Raises:
        ValueError: ``caches`` keeps nothing of the module's, or something in
            another shape or, the module writing it, in other rows.
    """
    if caches is not None:
        graph = shared(graph, caches.known())
    graph, folded = fold_constants(graph)
    if verify:
        check_graph(graph, "fold_constants")
    registry = registry or default_registry()
    graph = legalize(graph, registry, fmt)
    if verify:
        check_graph(graph, "legalize")
    selection = select(graph, registry, fmt)
    if verify:
        check_selection(graph, selection)
    relayouts = Relayouts(registry, fmt, hw)

    def lowered(runtimes: Runtimes | None) -> Plan:
        chosen, prices = choose(graph, selection, relayouts, cycles=cycles, runtimes=runtimes)
        if verify:
            check_layout(selection, chosen)
        whole, claims, runs = insert(graph, selection, chosen, relayouts)
        if verify:
            check_graph(whole, "relayout")
            check_selection(whole, claims, "relayout")
            check_relayouts(whole, chosen, runs)
        lowering = _Lowering(whole, claims, runs, prices)
        lowering.walk()
        return Plan(
            whole, lowering.units, lowering.placed, lowering.buffers, lowering.host, folded, fmt,
            lowering.persistent, caches,
        )  # fmt: skip

    covered = _priced(lowered, hw or Hardware(), dram=dram and cycles)
    if caches is not None:
        _same_rows(caches, covered)
    if verify:
        check_plan(covered)
    return covered
