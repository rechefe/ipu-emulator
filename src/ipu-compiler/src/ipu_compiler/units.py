"""A plan's data: its units (steps, elided index ops, host ops), the edges into them and where each value is placed.

:func:`ipu_compiler.planner.plan` makes a :class:`Plan`; the edge kinds are
described there. This module sits below the planner so its checks
(:mod:`ipu_compiler.verify`) and its readers need not import the passes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns import Match
from ipu_harness.manifest import KernelManifest
from ipu_harness.params import CasePlan

__all__ = [
    "SEAMS", "Edge", "EdgeKind", "Elided", "HostKind", "HostOp", "Lifetime", "Placed",
    "Plan", "Step", "Unit",
]  # fmt: skip

#: Why the host runs an op: no pattern anchored at it, a pattern whose
#: candidate is rejected, a candidate every kernel refuses, an index-only op
#: that moves data.
#: ``position``: it prepares a call's inputs from the position its caches are
#: written at (:func:`ipu_compiler.positions.prepared`), as the host prepares
#: a weight's rows.
HostKind = Literal["no_pattern", "rejected", "refused", "moves_data", "position"]

EdgeKind = Literal[
    "resident",
    "constant",
    "model_input",
    "host_compute",
    "repack",
    "readback",
    "pinned",
]

#: The edge kinds where data passes through the host between programs.
SEAMS = frozenset({"host_compute", "repack", "readback", "pinned"})


@dataclass(frozen=True)
class Edge:
    """One input of a step or a host op.

    Attributes:
        tensor: The kernel's tensor name, or the host op's argument position.
        value: The graph value (``None``: a constant the pattern makes).
        kind: What crosses (see the module docstring).
        source: Who made it: ``step 4``, ``host``, ``param``, ``input``.
        rows: The XMEM rows it takes in the reader's layout.
        first_row: Its first row within its buffer (a slice the host reads back).
    """

    tensor: str
    value: str | None
    kind: EdgeKind
    source: str
    rows: int
    first_row: int = 0

    @property
    def seam(self) -> bool:
        return self.kind in SEAMS


@dataclass(frozen=True)
class Placed:
    """Rows of a buffer that hold a value, and in which order (its storage)."""

    buffer: str
    first_row: int
    storage: np.ndarray = field(compare=False, repr=False)

    @property
    def rows(self) -> int:
        return int(self.storage.shape[0])


@dataclass(frozen=True)
class Choice:
    """A variant that could run a step (:mod:`ipu_compiler.layout`).

    Attributes:
        match: Its bindings.
        kernel: Its kernel's name.
        spans: The cases its tables are budgeted over (:attr:`Step.spans`).
        predicted: The cycles its kernel's model predicts, if it has one.
        host_rows: Rows its hand-overs take through the host, the steps around
            it as chosen.
        conversion: Cycles of the kernels that convert its hand-overs.
        chosen: It is the one that runs.
    """

    match: Match
    kernel: str
    spans: tuple[CasePlan, ...]
    predicted: float | None
    host_rows: float
    conversion: float
    chosen: bool


@dataclass
class Step:
    """A kernel invocation; ``predicted``: the cycles its kernel's model
    predicts (:mod:`ipu_compiler.cost`), ``None`` without one. ``cases``: the
    case at each position its tables are budgeted over
    (:func:`ipu_compiler.positions.cases`), when a parameter is known only at
    run time; ``case``, the lowest position's, stands for them elsewhere.
    ``choices``: what could run it, itself among them, when more than one variant can."""

    index: int
    match: Match
    manifest: KernelManifest
    case: CasePlan
    inputs: list[Edge]
    outputs: dict[str, Placed]
    alternatives: tuple[str, ...] = ()
    predicted: float | None = None
    cases: tuple[CasePlan, ...] = ()
    choices: tuple[Choice, ...] = ()

    @property
    def kernel(self) -> str:
        return self.manifest.name

    @property
    def spans(self) -> tuple[CasePlan, ...]:
        """The cases its tables are budgeted over."""
        return self.cases or (self.case,)


@dataclass
class Elided:
    """An index-only op folded away: its result is rows of its input."""

    node: Node
    source: str
    on: Literal["ipu", "host"]
    first_row: int = 0
    rows: int = 0


@dataclass
class HostOp:
    """An op the host runs."""

    node: Node
    reason: str
    inputs: list[Edge]
    kind: HostKind = "no_pattern"


Unit = Step | Elided | HostOp


@dataclass(frozen=True)
class Lifetime:
    """Where a buffer is live, as positions in ``Plan.units``: ``born`` its
    first writer, ``last`` its last reader (``len(units)`` for a graph result's; its
    writer when nothing reads it)."""

    born: int
    last: int


@dataclass
class Plan:
    """A covered graph."""

    graph: Graph
    units: list[Unit]
    placed: dict[str, Placed]
    buffers: dict[str, int]  # buffer -> rows
    host_values: set[str]
    folded: list[Node] = field(default_factory=list)
    fmt: str = "fp32"
    #: Each buffer that holds a cache from call to call, and the cache's value
    #: (an input the module writes, or a buffer of it): a kernel writes its new
    #: keys into the cache's own rows.
    persistent: dict[str, str] = field(default_factory=dict)
    #: The plan whose caches this one goes on with (``plan(graph, caches=...)``).
    beside: Plan | None = None

    def kept(self) -> dict[str, tuple[tuple[int, ...], Placed | None]]:
        """What it keeps from call to call, by its name in the module: the
        shape, and the rows of a cache that stays in XMEM (``None``: the host
        keeps it)."""
        cached = set(self.persistent.values())
        return {
            name: (self.graph.values[v].shape, self.placed[v] if v in cached else None)
            for name, v in self.states().items()
        }

    def states(self) -> dict[str, str]:
        """The value of each tensor it keeps from call to call, by its name in
        the module (an input's own): what the module writes in place, and what
        it reads of another plan's."""
        graph = self.graph
        values = [*graph.mutated, *(v for v in graph.shared if graph.users(v))]
        return {graph.values[v].target or v: v for v in values}

    def known(self) -> dict[str, tuple[tuple[int, ...], Placed | None]]:
        """:meth:`kept`, and what the plans :attr:`beside` it keep."""
        return {**(self.beside.known() if self.beside else {}), **self.kept()}

    @property
    def steps(self) -> list[Step]:
        return [u for u in self.units if isinstance(u, Step)]

    @property
    def host_ops(self) -> list[HostOp]:
        return [u for u in self.units if isinstance(u, HostOp)]

    @property
    def elided(self) -> list[Elided]:
        return [u for u in self.units if isinstance(u, Elided)]

    def seams(self) -> list[tuple[Unit, Edge]]:
        """Every edge where data goes through the host, with its reader."""
        return [
            (u, e) for u in self.units if isinstance(u, Step | HostOp) for e in u.inputs if e.seam
        ]

    def gaps(self) -> Counter[tuple[str, HostKind]]:
        """The host ops by (ATen op, why): the work list for kernels and patterns."""
        return Counter((u.node.op, u.kind) for u in self.host_ops)

    def positions(self) -> dict[int, int]:
        """Each step's position in :attr:`units`, by its index."""
        return {u.index: i for i, u in enumerate(self.units) if isinstance(u, Step)}

    def lifetimes(self) -> dict[str, Lifetime]:
        """Every buffer a step writes, and where it is live (a persistent one:
        everywhere)."""
        born: dict[str, int] = dict.fromkeys(self.persistent, 0)
        last: dict[str, int] = {}
        for i, unit in enumerate(self.units):
            if isinstance(unit, Step):
                for placed in unit.outputs.values():
                    born.setdefault(placed.buffer, i)
            if isinstance(unit, Step | HostOp):
                for e in unit.inputs:
                    if e.value is not None and e.value in self.placed:
                        last[self.placed[e.value].buffer] = i
        for name in self.graph.results:
            if name in self.placed:
                last[self.placed[name].buffer] = len(self.units)
        last |= dict.fromkeys(self.persistent, len(self.units))
        return {b: Lifetime(first, max(first, last.get(b, first))) for b, first in born.items()}
