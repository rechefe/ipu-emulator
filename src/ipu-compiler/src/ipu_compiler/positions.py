"""Kernel parameters the host computes on every call, from a run-time position.

A decode step writes its keys and values into a cache at a position known only
when it runs. The plan, the programs and the memory map are fixed all the same:
one integer parameter of one kernel (``gemm_tm``'s ``key_offset``: a few CRs)
changes from call to call. A :class:`Position` says which graph value it is
read from and which values it may take; a match holds it beside its fixed
parameters (:attr:`ipu_compiler.patterns.Match.runtime`), which name the
lowest position.

:func:`cases` checks when planning that the kernel takes the positions, in
tensors of one size, and gives the cases a step's tables are budgeted over: a
walk depends on the position's lane and tile, so its widest is at a tile's
edge. The executor plans the call's own case before anything runs.

:func:`prepared` names the nodes that only prepare such a call's inputs: what
reads the position and constants alone (RoPE's rows of the cos and sin tables,
the mask of the keys not written yet). The host computes them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from ipu_compiler.capture import Graph
from ipu_harness.manifest import KernelManifest
from ipu_harness.params import CasePlan, PlanError, plan_case
from ipu_isa.geometry import LANES

__all__ = ["CACHE_WRITE", "Position", "PositionError", "cases", "prepared"]

#: The op a cache's update is (:mod:`ipu_compiler.ops`).
CACHE_WRITE = "ipu.cache_write.default"


class PositionError(ValueError):
    """A call's position is none the plan was made for."""


@dataclass(frozen=True)
class Position:
    """The first of ``count`` consecutive places along an axis, read from the
    integer value ``value`` (a place each) on every call.

    Attributes:
        value: The graph value (the host's: an input, or computed from one).
        count: The places written.
        length: The places the axis has.
    """

    value: str
    count: int
    length: int

    @property
    def last(self) -> int:
        """The highest first place: from 0 to here every one is legal."""
        return self.length - self.count

    def first(self, places: torch.Tensor) -> int:
        """The first of ``places`` (this call's ``value``).

        Raises:
            PositionError: They are not ``count`` consecutive places of the axis.
        """
        at = [int(p) for p in places.reshape(-1)]
        if len(at) != self.count or at != list(range(at[0], at[0] + self.count)):
            raise PositionError(
                f"{self.value} = {at}: a cache takes {self.count} consecutive position(s) a call"
            )
        if not 0 <= at[0] <= self.last:
            raise PositionError(
                f"{self.value} = {at}: the cache has the positions 0..{self.length - 1}"
            )
        return at[0]

    def edges(self) -> list[int]:
        """The positions between which a kernel's walk only shifts: where a
        window starts on a tile, ends on one, or crosses one, in the first
        tiles and the last."""
        lanes = {0, 1, LANES - 1, -self.count % LANES, (1 - self.count) % LANES}
        tiles = {0, 1, self.last // LANES - 1, self.last // LANES}
        found = {t * LANES + lane for t in tiles for lane in lanes}
        return sorted({0, self.last, *(p for p in found if 0 <= p <= self.last)})

    def checked(self) -> list[int]:
        """The positions planning tries: every lane of the first tiles and of
        the last, and every tile's first."""
        ends = {*range(min(2 * LANES, self.last)), *range(max(0, self.last - LANES), self.last)}
        return sorted({*ends, *range(0, self.last, LANES), *self.edges()})


def cases(
    kernel: KernelManifest, case: CasePlan, runtime: Mapping[str, Position]
) -> tuple[CasePlan, ...] | str:
    """``case`` at each position its tables are budgeted over (``case`` alone
    without ``runtime``), or why the kernel does not take every position."""
    if not runtime:
        return (case,)
    ((name, position),) = runtime.items()  # one run-time parameter a kernel
    fixed = tuple(sorted((k, v) for k, v in case.params.items() if k != name))
    return _cases(_Kernel(kernel), fixed, name, position.count, position.length, case.format)


class _Kernel:
    """A manifest compared by its folder (a manifest does not hash)."""

    def __init__(self, manifest: KernelManifest) -> None:
        self.manifest = manifest

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Kernel) and self.manifest.directory == other.manifest.directory

    def __hash__(self) -> int:
        return hash(self.manifest.directory)


@lru_cache(maxsize=256)
def _cases(  # noqa: PLR0913 -- the key: two layers' caches of one shape share the answer
    kernel: _Kernel, fixed: tuple[Any, ...], name: str, count: int, length: int, fmt: Any
) -> tuple[CasePlan, ...] | str:
    position = Position("", count, length)
    kept: list[CasePlan] = []
    edges = set(position.edges())
    for at in position.checked():
        try:
            case = plan_case(kernel.manifest, {**dict(fixed), name: at}, fmt)
        except PlanError as error:
            return f"refuses position {at}: {error.reason}"
        if kept and (case.shapes != kept[0].shapes or case.pins != kept[0].pins):
            return f"takes tensors of other sizes at position {at}"
        if at in edges:
            kept.append(case)
    return tuple(kept)


#: Ops a rotation's angles go through: in FP32 a large position would lose bits there.
_TRIG = frozenset({"aten.cos.default", "aten.sin.default"})
#: The ops that make a position an input of a network of its own (an embedding's MLP).
_LAYERS = frozenset({"aten.linear.default", "aten.convolution.default"})


def prepared(graph: Graph) -> frozenset[str]:
    """The nodes that read only the positions the graph's caches are written at
    and constants (none in a graph without a cache). A Linear on a position
    is a layer, not preparation, unless a cosine or sine reads it."""
    sources = _sources(graph)
    if not sources:
        return frozenset()
    derived: set[str] = set(sources)
    angles = _read_by_trig(graph)
    found = []
    for node in graph.nodes:
        given = [v for v in node.reads if graph.values[v].data is None]
        if not given or not derived.issuperset(given):
            continue
        if node.op in _LAYERS and node.out not in angles:
            continue
        derived.add(node.out)
        found.append(node.name)
    return frozenset(found)


def _sources(graph: Graph) -> set[str]:
    """The integer inputs the places of the graph's cache updates come from."""
    todo = [str(n.arguments()["at"]) for n in graph.nodes if n.op == CACHE_WRITE]
    found: set[str] = set()
    while todo:
        value = todo.pop()
        node = graph.producer(value)
        if node is not None:
            todo += node.reads
        elif graph.values[value].data is None and not graph.values[value].floating:
            found.add(value)
    return found


def _read_by_trig(graph: Graph) -> set[str]:
    read: set[str] = set()
    for node in reversed(graph.nodes):
        if node.op in _TRIG or node.out in read:
            read |= set(node.reads)
    return read
