"""Which nodes each kernel step covers (instruction selection).

:func:`select` asks the patterns anchored at every node for their candidates
(:func:`~ipu_compiler.patterns.candidates`) and the registry which kernels
accept each. Every accepted candidate is an *option*: a set of nodes one
step can cover. The cover is the set of disjoint options that covers the
most nodes; between covers of as many nodes, the one with fewer steps (more
fused); then the patterns' preference. It is chosen exactly (a maximum-weight
set packing, by dynamic programming over each group of options that share
nodes: :func:`_best`), not greedily in graph order: a Linear that fuses its SiLU strands
the product SwiGLU multiplies it by, where the bare Linear and ``silu(g) * u``
cover all three nodes (the optimal tiling of Aho, Ganapathi and Tjiang's
twig and of BURS, over a DAG's matches). The groups are small: options
overlap only within a few neighbouring ops.

A claim keeps every way to run it: each candidate that covers exactly the
claimed nodes, with each kernel that accepts it. Those *variants* differ in
how they store their tensors (channel-major or time-major, one kernel's pack
or another's) and in runtime. An element-wise step takes whole rows whatever they hold, so it
is also offered in each storage a neighbour reads or writes. They are in preference order (the patterns'
priority, then the registry's cost). Which one runs is not decided here but by
:mod:`ipu_compiler.layout`, over the whole graph: the fewest rows through the
host, then the fewest predicted cycles, then this order.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ipu_compiler import cost, storage
from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns import Match, Reject, candidates, concat, elementwise
from ipu_compiler.positions import cases, prepared
from ipu_compiler.units import HostKind
from ipu_harness.params import CasePlan, plan_case
from ipu_harness.registry import Verdict

__all__ = ["Claim", "Selection", "Variant", "select", "takes"]


@dataclass(frozen=True)
class Variant:
    """One way to run a claim: a candidate and a kernel that accepts it.

    Attributes:
        match: The candidate (its bindings: which value is which tensor).
        verdict: The registry's answer for that kernel (its parameters).
        case: The kernel's case for them (its tensors' packs and rows).
        cases: The case at each position its tables are budgeted over, for a
            run-time parameter (:func:`ipu_compiler.positions.cases`).
    """

    match: Match
    verdict: Verdict
    case: CasePlan
    cases: tuple[CasePlan, ...] = ()

    @property
    def kernel(self) -> str:
        assert self.verdict.kernel is not None
        return self.verdict.kernel.name

    @property
    def cycles(self) -> float | None:
        """The cycles its kernel's model predicts (at the slowest position);
        ``None`` without one."""
        spans = [case.params for case in self.cases] or [self.verdict.params]
        found = [cost.predicted(self.kernel, params) for params in spans]
        known = [cycles for cycles in found if cycles is not None]
        return max(known) if len(known) == len(found) else None


@dataclass(frozen=True)
class Claim:
    """Nodes one kernel step covers, and the variants that can run it.

    Attributes:
        nodes: The covered nodes.
        last: The last of them in graph order: where the step runs.
        variants: Every variant, the preferred first (pattern priority,
            then the registry's cost): the layout pass picks one.
    """

    nodes: tuple[str, ...]
    last: str
    variants: tuple[Variant, ...]


@dataclass
class Selection:
    """The claims, and why every other anchor is no kernel's.

    Attributes:
        claims: Each claim, by its last node.
        covered: Each covered node, the last node of its claim.
        refused: Each anchor no claim covers: why (``rejected``: no pattern
            fits; ``refused``: the registry takes no candidate).
    """

    claims: dict[str, Claim] = field(default_factory=dict)
    covered: dict[str, str] = field(default_factory=dict)
    refused: dict[str, tuple[HostKind, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Option:
    """Nodes one step can cover, the ``rank``-th choice at its anchor."""

    anchor: str
    nodes: frozenset[str]
    variants: tuple[Variant, ...]
    rank: int

    @property
    def weight(self) -> int:
        """Covered nodes first, then one step fewer, then the preference."""
        return len(self.nodes) * 1_000_000 - 1_000 - self.rank


def select(graph: Graph, registry: Any, fmt: str) -> Selection:
    """The cover of the graph's nodes by kernel steps (see the module docstring)."""
    out = Selection()
    position = {n.name: i for i, n in enumerate(graph.nodes)}
    options, why = _options(graph, registry, fmt)
    for option in _pack(options, position):
        last = max(option.nodes, key=position.__getitem__)
        nodes = tuple(sorted(option.nodes, key=position.__getitem__))
        out.claims[last] = Claim(nodes, last, option.variants)
        for n in nodes:
            out.covered[n] = last
    for option in options:
        if option.anchor not in out.covered and option.anchor not in why:
            near = sorted(option.nodes - {option.anchor})
            other = next((out.covered[n] for n in near if n in out.covered), "")
            why[option.anchor] = ("rejected", f"its candidates overlap the step at {other}")
    out.refused = {n: w for n, w in why.items() if n not in out.covered}
    return out


def _options(
    graph: Graph, registry: Any, fmt: str
) -> tuple[list[_Option], dict[str, tuple[HostKind, str]]]:
    """Every node set some kernel can cover, by anchor, most fused first; and
    why each anchor without one has none."""
    options: list[_Option] = []
    why: dict[str, tuple[HostKind, str]] = {}

    def add(node: Node, found: list[Match] | Reject | None) -> None:
        got = _node_options(graph, registry, fmt, node, found)
        if isinstance(got, tuple):
            why[node.name] = got
        else:
            options.extend(got)

    ready = prepared(graph)
    for node in graph.nodes:
        if node.name in ready:
            why[node.name] = ("position", "input preparation: it reads only the position")
        else:
            add(node, candidates(graph, node, without=ready))
    # A concatenation's candidates are its readers' storages: after theirs, the
    # last first (a concatenation read by another one).
    held: storage.Held = {}  # the storages offered, equal ones once: each variant keeps its own
    for node in reversed(graph.nodes):
        if node.name in ready:
            continue
        if node.op == concat.CAT:
            wanted = _read_as(graph, node.out, options) or _stacked(graph, node, options)
            add(node, concat.candidates(graph, node, wanted))
        else:
            _store_as_neighbours(graph, registry, fmt, options, node, _read_as, held)
    for node in graph.nodes:
        _store_as_neighbours(graph, registry, fmt, options, node, _written_as, held)
    return options, why


def _store_as_neighbours(  # noqa: PLR0913 -- the pass's state, one caller
    graph: Graph,
    registry: Any,
    fmt: str,
    options: list[_Option],
    node: Node,
    neighbours: Callable[[Graph, str, list[_Option]], list[np.ndarray]],
    held: storage.Held,
) -> None:
    """Add to each element-wise option anchored at ``node`` a variant for each
    storage its result is read in (or an operand written in) that it has none
    for: such a kernel takes whole rows, whatever they hold."""
    for i, option in enumerate(options):
        if option.anchor != node.name or option.variants[0].match.op not in elementwise.ON_ROWS:
            continue
        match = option.variants[0].match
        shape = graph.values[match.outputs[0].value or ""].shape
        values = [match.outputs[0].value] if neighbours is _read_as else [
            b.value for b in match.inputs if b.value and graph.values[b.value].shape == shape
        ]  # fmt: skip
        have = [v.match.outputs[0].stored(graph, v.case) for v in option.variants]
        found: list[Match] = []
        for value in dict.fromkeys(values):
            for wanted in neighbours(graph, str(value), options):
                if any(storage.same(wanted, h) for h in have):
                    continue
                have.append(wanted)
                made = elementwise.stored_as(graph, match, storage.once(held, wanted))
                found += [] if made is None else [made]
        more = _variants(graph, found, registry, fmt, [])
        options[i] = replace(option, variants=(*option.variants, *more))


def _stacked(graph: Graph, node: Node, options: list[_Option]) -> list[np.ndarray]:
    """For a concatenation no kernel reads: its two parts one under the other,
    in each storage both are written in."""
    arguments = node.arguments()
    parts = arguments["tensors"]
    if len(parts) != 2:
        return []
    sizes = [graph.values[v].shape[arguments["dim"]] for v in parts]
    ids = np.split(storage.index(graph.values[node.out].shape), [sizes[0]], arguments["dim"])
    first, second = (np.concatenate([[0], i.ravel()]).astype(np.int64) for i in ids)
    return [
        np.concatenate([first[a], second[b]])
        for a in _written_as(graph, parts[0], options)
        for b in _written_as(graph, parts[1], options)
        if storage.same(a, b)
    ]


def _written_as(graph: Graph, value: str, options: list[_Option]) -> list[np.ndarray]:
    """Every storage some option's variant writes ``value`` in (each once),
    itself or as rows of what it writes (index-only ops between)."""
    *_, (source, path) = storage.sources(graph, value)
    made = graph.producer(source)
    out: list[np.ndarray] = []
    for option in options:
        if made is None or made.name not in option.nodes:
            continue
        for v in option.variants:
            for b in v.match.outputs:
                have = b.stored(graph, v.case) if b.value == source else None
                if have is not None and path:
                    have = storage.in_place(graph, path, have)
                if have is not None and not any(storage.same(have, s) for s in out):
                    out.append(have)
    return out


def _read_as(graph: Graph, value: str, options: list[_Option]) -> list[np.ndarray]:
    """Every storage some option's variant reads ``value`` in (each once),
    itself or all of it through index-only ops."""
    out: list[np.ndarray] = []
    for read, path in _relabelled(graph, value):
        readers = {u.name for u in graph.users(read)}
        for option in options:
            if readers.isdisjoint(option.nodes):
                continue
            for v in option.variants:
                have = concat.reads(graph, v.match, v.case, read)
                if have is not None and path:  # as elements of ``value``
                    have = np.concatenate([[0], storage.elements(graph, path)])[have]
                if have is not None and not any(storage.same(have, s) for s in out):
                    out.append(have)
    return out


def _relabelled(graph: Graph, value: str) -> list[tuple[str, list[Node]]]:
    """``value`` and each value that is all of it, its axes in another order or
    grouped otherwise, with the ops between."""
    found: list[tuple[str, list[Node]]] = [(value, [])]
    for read, path in found:  # grows as it is walked
        for user in graph.users(read):
            whole = graph.values[user.out].numel == graph.values[value].numel
            if user.op in storage.ALIAS_OPS and whole:
                found.append((user.out, [*path, user]))
    return found


def _node_options(
    graph: Graph, registry: Any, fmt: str, node: Node, found: list[Match] | Reject | None
) -> list[_Option] | tuple[HostKind, str]:
    """``node``'s options from its candidates ``found``, or why it has none."""
    if found is None:
        return []
    if isinstance(found, Reject):
        return ("rejected", found.reason)
    floating = [m for m in found if _floating(graph, m)]
    if not floating:
        return ("rejected", "a tensor that is not floating point (kernels take floats)")
    found = floating
    reasons: list[str] = []
    mine: list[_Option] = []
    for nodes in dict.fromkeys(frozenset(m.nodes) for m in found):
        group = [m for m in found if frozenset(m.nodes) == nodes]
        variants = _variants(graph, group, registry, fmt, reasons)
        if variants:
            mine.append(_Option(node.name, nodes, tuple(variants), len(mine)))
    return mine if mine else ("refused", "; ".join(reasons))


def takes(graph: Graph, registry: Any, fmt: str, node: Node) -> bool:
    """Whether a kernel takes a candidate of the patterns anchored at ``node``
    as the graph is (legalisation rewrites only what none takes)."""
    options = _node_options(graph, registry, fmt, node, candidates(graph, node))
    return isinstance(options, list) and bool(options)


def _floating(graph: Graph, match: Match) -> bool:
    """Whether every tensor ``match`` hands a kernel is floating point (a
    bool mask or integer indices stay on the host)."""
    bound = (*match.inputs, *match.outputs)
    return all(b.value is None or graph.values[b.value].floating for b in bound)


def _pack(options: list[_Option], position: Mapping[str, int]) -> list[_Option]:
    """The disjoint options of most total weight: per group of options that
    share nodes (union-find), exactly (:func:`_best`)."""
    parent = list(range(len(options)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for i, option in enumerate(options):
        for n in option.nodes:
            if n in owner:
                parent[root(i)] = root(owner[n])
            owner[n] = i
    groups: dict[int, list[_Option]] = {}
    for i, option in enumerate(options):
        groups.setdefault(root(i), []).append(option)
    return [o for group in groups.values() for o in _best(group, position)]


def _best(group: list[_Option], position: Mapping[str, int]) -> list[_Option]:
    """The maximum-weight disjoint subset of ``group`` (exact).

    Dynamic programming over the options in graph order: a state is the set
    of nodes taken that a later option still covers (the frontier), with the
    best weight reaching it. A chain of fusable options (a Linear+ReLU MLP,
    where every activation is offered to two Linears) keeps the frontier to a
    few nodes, so the work grows with the group, not exponentially; a group
    of another shape is still solved exactly.
    """
    order = sorted(group, key=lambda o: (min(position[n] for n in o.nodes), -o.weight, o.rank))
    later = [frozenset[str]()] * (len(order) + 1)
    for i in range(len(order) - 1, -1, -1):
        later[i] = later[i + 1] | order[i].nodes
    states: dict[frozenset[str], _State] = {frozenset(): (0, ())}
    for i, option in enumerate(order):
        ahead = later[i + 1]
        nxt: dict[frozenset[str], _State] = {}
        for used, (total, chosen) in states.items():
            _keep(nxt, used & ahead, (total, chosen))
            if used.isdisjoint(option.nodes):
                _keep(nxt, (used | option.nodes) & ahead, (total + option.weight, (*chosen, i)))
        states = nxt
    _, chosen = max(states.values(), key=lambda v: v[0])
    return [order[i] for i in chosen]


#: A packing state's best weight and the options (indices) reaching it.
_State = tuple[int, tuple[int, ...]]


def _keep(states: dict[frozenset[str], _State], used: frozenset[str], value: _State) -> None:
    if used not in states or value[0] > states[used][0]:
        states[used] = value


def _binds(graph: Graph, match: Match, case: CasePlan) -> str | None:
    """Why ``case``'s kernel cannot take ``match``'s bindings, or ``None``.

    A pattern names the kernel's tensors (``x``, ``wb``, ``y``) and views each
    graph value as that tensor's logical array. Two kernels of one op may
    name or lay out a tensor differently (the older channel-major
    convolutions take ``x`` as ``[C, H, W]``, the pixel-major ones as
    ``[H, W, C]``), so a kernel runs a candidate only when it has each tensor
    the candidate binds, at the shape the binding makes.
    """
    tensors = case.manifest.tensors
    for b in (*match.inputs, *match.outputs):
        if b.tensor not in tensors:
            return f"has no tensor {b.tensor}"
        got = tuple(np.shape(b.view(storage.index(b.shape(graph)))))
        if got != tuple(case.shapes[b.tensor]):
            return f"takes {b.tensor} as {list(case.shapes[b.tensor])}, not {list(got)}"
    return None


def _variants(
    graph: Graph, group: list[Match], registry: Any, fmt: str, reasons: list[str]
) -> list[Variant]:
    """Each candidate of ``group`` (one node set) with each kernel that
    accepts it and binds its tensors, the preferred first. The refusals are
    added to ``reasons``."""
    out: list[Variant] = []
    for candidate in group:
        accepted = registry.accepting(candidate.op, format=fmt, **dict(candidate.params))
        if not accepted:
            verdict = registry.resolve(candidate.op, format=fmt, **dict(candidate.params))
            reasons.append(f"{candidate.label}: {verdict.reason}")
        for verdict in accepted:
            case = plan_case(verdict.kernel, verdict.params, fmt)
            unbound = _binds(graph, candidate, case)
            if unbound is not None:
                reasons.append(f"{candidate.label}: {verdict.kernel_name} {unbound}")
                continue
            spans = cases(verdict.kernel, case, candidate.runtime)
            if isinstance(spans, str):
                reasons.append(f"{candidate.label}: {verdict.kernel_name} {spans}")
                continue
            out.append(Variant(candidate, verdict, case, spans if candidate.runtime else ()))
    return out
