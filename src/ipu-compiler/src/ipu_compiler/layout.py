"""Which variant runs each claim (layout assignment).

Selection (:mod:`ipu_compiler.selection`) fixes which nodes each step
covers, but not how its tensors are stored: a claim's variants (another
pattern over the same nodes, another kernel of the same op) keep their
inputs and outputs in different row orders. A producer stored as its reader
does not take it costs a *repack* (read back, rearranged, written by the
host); an index-only op between them (a slice, a permute) may be free under
one storage and move data under another. Choosing each step's variant on its
own, in graph order, can force a later step to repack; so the choice is made
here, over the whole graph at once.

The problem is a Partitioned Boolean Quadratic Problem (PBQP, Scholz and
Eckstein 2002; the form LLVM's PBQP register allocator and Eckstein et al.'s
SSA-graph instruction selector solve): one variable per claim with more than
one variant; a cost per choice (its kernel's predicted cycles when every
variant of the claim has a model, :mod:`ipu_compiler.cost`; plus a small one
for each place down the preference order, so preference only breaks ties); a
cost matrix per pair of claims that hand a value over (the rows crossing the
host for each pair of choices). :func:`solve` reduces it (R0, RI, RII: exact;
RN: a local choice when every node has three neighbours or more) and reads
the choices back. Chains and trees, the common case, are solved exactly.

A hand-over a kernel can convert (:mod:`ipu_compiler.relayout`: rows in
another order, a range of them, channel-major to pixel-major) costs that
kernel's cycles, not host rows. Each reader's is counted, though readers of one storage share a step.

Host work is a last resort, not a price: the fewest rows through the host
first, then the fewest cycles (or least time, where ``runtimes`` prices the
choices: :func:`choose`). A row is weighted above every claim's spread
of cycles added together, so no saving in cycles buys one. The rows counted:
a repack reads the producer's rows and writes the reader's; an index-only op
that moves data, or whose result starts past its buffer's first row (a table
starts at its buffer's first bank), and that no kernel copies, reads its
source and writes its result. A
concatenation is a claim like any other (the ``concat`` kernel's,
:mod:`ipu_compiler.patterns.concat`). A value read by the host or a graph
result is counted the same under every choice (not at all).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from ipu_compiler import storage
from ipu_compiler.capture import Graph, Node
from ipu_compiler.relayout import Relayouts, kept_rows, origin
from ipu_compiler.selection import Claim, Selection, Variant

__all__ = ["PREFERENCE", "assign", "choose", "solve"]

#: The cost of each place down a claim's preference order: below one cycle,
#: so it only breaks ties between choices that cost as much.
PREFERENCE = 1e-6


def assign(
    graph: Graph, selection: Selection, relayouts: Relayouts, *, cycles: bool = True
) -> dict[str, Variant]:
    """The variant each claim runs, by the claim's last node: the fewest rows
    through the host, then the fewest predicted cycles (without ``cycles``:
    the fewest conversions, then the preference order)."""
    return choose(graph, selection, relayouts, cycles=cycles)[0]


#: A claim's variants' hand-overs, each neighbour as chosen: ``(rows through
#: the host, cycles of the kernels that convert)``, in the variants' order.
Prices = Mapping[str, list[tuple[float, float]]]


#: What each variant of a claim costs on its own, in place of its predicted
#: cycles, by the claim's last node: ``None`` where a variant has no price,
#: infinite where it cannot run.
Runtimes = Mapping[str, Sequence[float | None]]


def choose(
    graph: Graph,
    selection: Selection,
    relayouts: Relayouts,
    *,
    cycles: bool = True,
    runtimes: Runtimes | None = None,
) -> tuple[dict[str, Variant], Prices]:
    """:func:`assign`'s variants, and what each variant of a claim with several
    would cost at its hand-overs. ``runtimes`` replaces the predicted cycles of
    the claims it names (:func:`ipu_compiler.planner.plan`'s ``dram``)."""
    claims = selection.claims
    variable = {last for last, c in claims.items() if len(c.variants) > 1}
    if not variable:
        return {last: c.variants[0] for last, c in claims.items()}, {}
    given = runtimes or {}
    costs = {
        last: _runtime(given.get(last, [v.cycles for v in claims[last].variants]), cycles)
        for last in variable
    }
    handovers: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for consumer in claims.values():
        read = {b.value for v in consumer.variants for b in v.match.inputs if b.value is not None}
        for value in sorted(read):
            found = origin(graph, selection, value)
            if found is None:
                held = kept_rows(graph, value)
                if held is not None and consumer.last in variable:  # a cache's rows are fixed
                    cache, stored, path = held
                    wanted = _wanted(graph, consumer, value)
                    rows, steps = _reads(graph, (cache, stored, path), wanted, relayouts)
                    handovers.append((cache, consumer.last, rows[None], steps[None]))
                continue
            producer = found[0]
            if producer.last not in variable and consumer.last not in variable:
                continue
            rows, steps = _handover(graph, found, consumer, value, relayouts)
            handovers.append((producer.last, consumer.last, rows, steps))
    priced = handovers
    if not cycles:
        handovers = [(u, v, rows, (steps > 0).astype(float)) for u, v, rows, steps in handovers]
    # A row weighs more than any cycles saved: every claim's and every conversion's.
    row = 1.0 + sum(float(np.ptp(c)) for c in costs.values())
    row += sum(float(np.ptp(steps)) for *_, steps in handovers)
    edges: dict[tuple[str, str], np.ndarray] = {}
    for u, v, rows, steps in handovers:
        _add(costs, edges, variable, u, v, row * rows + steps)
    chosen = solve(costs, edges)
    runs = {last: c.variants[chosen.get(last, 0)] for last, c in claims.items()}
    return runs, _prices({last: len(claims[last].variants) for last in variable}, chosen, priced)


def _prices(
    sizes: Mapping[str, int],
    chosen: Mapping[str, int],
    handovers: list[tuple[str, str, np.ndarray, np.ndarray]],
) -> Prices:
    """Each variable claim's hand-overs (``sizes``: its variants), the others as ``chosen``."""
    total = {last: np.zeros((2, n)) for last, n in sizes.items()}
    for u, v, rows, steps in handovers:
        both = np.stack([rows, steps])
        if u in total:
            total[u] += both[:, :, chosen.get(v, 0)]
        if v in total:
            total[v] += both[:, chosen.get(u, 0), :]
    return {last: [(float(r), float(c)) for r, c in t.T] for last, t in total.items()}


def _runtime(times: Sequence[float | None], cycles: bool) -> np.ndarray:
    """Each variant's cost on its own: with ``cycles``, its time (``times``),
    a variant without a prediction after every predicted one (just above the
    slowest: it is not weighed against them, nor do they lose their order), one
    that cannot run (an infinite time) after those; plus its place in the
    preference order."""
    preference = PREFERENCE * np.arange(len(times))
    cannot = np.array([t == math.inf for t in times])
    known = [t for t in times if t is not None and t != math.inf]
    after = max(known, default=0.0) + 1.0
    if not cycles or not known:
        return preference + after * cannot
    runtime = [after if t is None else min(t, after + 1.0) for t in times]
    return np.array(runtime, dtype=float) + preference


def _handover(
    graph: Graph,
    source: tuple[Claim, str, list[Node]],
    consumer: Claim,
    value: str,
    relayouts: Relayouts,
) -> tuple[np.ndarray, np.ndarray]:
    """For each (producer choice, consumer choice), the producer's output
    read as ``value`` (``source``: :func:`~ipu_compiler.relayout.origin`'s answer): the rows through
    the host, and the cycles of the kernels that convert it."""
    producer, out, path = source
    wanted = _wanted(graph, consumer, value)
    found = []
    for p in producer.variants:
        binding = next(b for b in p.match.outputs if b.value == out)
        stored = binding.stored(graph, p.case)
        found.append(_reads(graph, (out, stored, path), wanted, relayouts))
    return np.array([rows for rows, _ in found]), np.array([cycles for _, cycles in found])


def _wanted(graph: Graph, consumer: Claim, value: str) -> list[list[np.ndarray]]:
    """The rows each of ``consumer``'s variants reads ``value`` in."""
    return [
        [b.stored(graph, c.case) for b in c.match.inputs if b.value == value]
        for c in consumer.variants
    ]


def _reads(
    graph: Graph,
    source: tuple[str, np.ndarray, list[Node]],
    wanted_by: list[list[np.ndarray]],
    relayouts: Relayouts,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_handover` for one producer choice: ``source`` is the value
    whose rows are read, those rows, and the index-only ops to the value read;
    ``wanted_by`` is :func:`_wanted`'s answer."""
    out, stored, path = source
    matrix = np.zeros(len(wanted_by))
    cycles = np.zeros_like(matrix)
    have = storage.in_place(graph, path, stored)
    for j, inputs in enumerate(wanted_by):
        for wanted in inputs:
            if storage.same(have, wanted):
                continue
            step = relayouts.cycles(graph, out, path, stored, wanted)
            if step is None:  # the host repacks it, or runs an index-only op: reads, writes
                matrix[j] += stored.shape[0] if have is None else have.shape[0]
                matrix[j] += wanted.shape[0]
            else:
                cycles[j] += step
    return matrix, cycles


def _add(
    costs: dict[str, np.ndarray],
    edges: dict[tuple[str, str], np.ndarray],
    variable: set[str],
    u: str,
    v: str,
    matrix: np.ndarray,
) -> None:
    """Add ``matrix`` (``u``'s choices by ``v``'s) to the problem: an edge
    between two variables, or a cost of the one that is variable."""
    if u in variable and v in variable:
        if u > v:
            u, v, matrix = v, u, matrix.T
        edges[(u, v)] = edges.get((u, v), 0) + matrix
    elif u in variable:
        costs[u] = costs[u] + matrix[:, 0]
    else:
        costs[v] = costs[v] + matrix[0, :]


class _Problem:
    """A PBQP instance being reduced: each variable's cost vector, and the
    matrices between them (``adj[u][v]``: ``u``'s choices by ``v``'s)."""

    def __init__(
        self, costs: Mapping[str, np.ndarray], edges: Mapping[tuple[str, str], np.ndarray]
    ) -> None:
        self.cost = {u: np.asarray(c, dtype=float).copy() for u, c in costs.items()}
        self.adj: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        for (u, v), matrix in edges.items():
            self.link(u, v, np.asarray(matrix, dtype=float))

    def link(self, u: str, v: str, matrix: np.ndarray) -> None:
        if v in self.adj[u]:
            matrix = self.adj[u][v] + matrix
        self.adj[u][v], self.adj[v][u] = matrix, matrix.T

    def reduce(self, u: str) -> tuple[dict[str, np.ndarray], int | None]:
        """Take ``u`` out, folding its costs into its neighbours (RI, RII
        exactly; RN by fixing its choice): its edges, and the fixed choice."""
        near = dict(self.adj[u])
        cost, fixed = self.cost, None
        if len(near) == 1:
            ((v, m),) = near.items()
            cost[v] = cost[v] + (cost[u][:, None] + m).min(axis=0)
        elif len(near) == 2:
            (v, mv), (w, mw) = sorted(near.items(), key=lambda item: item[0])
            joint = (cost[u][:, None, None] + mv[:, :, None] + mw[:, None, :]).min(axis=0)
            self.link(v, w, joint)
        elif len(near) > 2:
            fixed = int(np.argmin(cost[u] + sum(m.min(axis=1) for m in near.values())))
            for v, m in near.items():
                cost[v] = cost[v] + m[fixed]
        for v in near:
            del self.adj[v][u]
        del self.adj[u]
        return near, fixed


def solve(
    costs: Mapping[str, np.ndarray], edges: Mapping[tuple[str, str], np.ndarray]
) -> dict[str, int]:
    """A PBQP solution: a choice per variable minimising the sum of
    ``costs[u][choice]`` and ``edges[(u, v)][choice u, choice v]``.

    Reduces degree-0, 1 and 2 variables exactly (R0, RI, RII), and a
    variable of a higher degree heuristically (RN: the choice cheapest
    against its neighbours' best), then reads the choices back in reverse.
    Deterministic: ties go to the lower choice, then the lower name.
    """
    problem = _Problem(costs, edges)
    left = set(problem.cost)
    stack: list[tuple[str, np.ndarray, dict[str, np.ndarray], int | None]] = []
    while left:
        u = min(left, key=lambda n: (min(len(problem.adj[n]), 3), n))
        own = problem.cost[u].copy()
        near, fixed = problem.reduce(u)
        stack.append((u, own, near, fixed))
        left.remove(u)
    chosen: dict[str, int] = {}
    for u, own, near, fixed in reversed(stack):
        if fixed is None:
            fixed = int(np.argmin(own + sum(m[:, chosen[v]] for v, m in near.items())))
        chosen[u] = fixed
    return chosen
