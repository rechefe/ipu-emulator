"""Hand-overs that need a value's rows in another order, as kernel steps.

Layout (:mod:`ipu_compiler.layout`) picks variants that hand their tensors
over in place where it can. Where it cannot (a patch unfold between a
pixel-major convolution and a token-major LayerNorm; a channel-major
convolution read by a pixel-major one), a kernel that reads the rows as they
are and writes them as the reader takes them can sit between:

* ``permute_rows``: the reader takes rows of the buffer in an order that four
  nested loops step through: an exchange of axes of a grid of rows, a range of
  them (a table starts at its buffer's first bank: a slice further on needs
  its own), each repeated (a broadcast batch, nearest upsampling). Index-only
  ops between producer and reader are part of the copy;
* ``regroup_rows``: several short vectors a row (a token's heads side by side),
  or one a row (a norm over each head);
* ``splice_lanes``: a range of each token's features (one of the two halves a
  channel split makes), from any lane on;
* ``cm_tm_convert``: channel-major planes to pixel-major rows, or back, and a
  matrix to its transpose.

Where one does not, two in a row may (heads joined, then transposed; windows
back in raster order, then the padding cut off).

:class:`Relayouts` answers which kernel does it, if any (layout prices the
hand-over with it); :func:`insert` adds the steps once the variants are
chosen: a node of the identity op ``ipu.relayout``, its result the same
tensor, stored as the reader takes it (or, the index-only ops part of the copy,
a node whose target replays them: :class:`Replay`). Two readers that take a value in the
same rows share one. What no kernel converts stays a ``repack`` seam.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
import torch

from ipu_compiler import storage
from ipu_compiler.capture import Graph, Node, ref
from ipu_compiler.memory import Hardware, own_banks
from ipu_compiler.patterns.conv2d import RINGS, channel_major
from ipu_compiler.patterns.core import Binding, Match, op_overload, pixel_major
from ipu_compiler.selection import Claim, Selection, Variant
from ipu_harness.params import plan_case
from ipu_isa.geometry import LANES

__all__ = [
    "OP",
    "OPS",
    "PICKS",
    "Copy",
    "Relayouts",
    "Replay",
    "insert",
    "kept_rows",
    "loops",
    "origin",
    "picked",
    "row_order",
]

#: The registry ops a hand-over queries.
OPS = ("permute_rows", "regroup_rows", "splice_lanes", "cm_tm_convert")
#: Those that can read more than they write: an index-only op is part of the copy.
PICKS = ("permute_rows", "splice_lanes")
#: The identity op a conversion's node is (:mod:`ipu_compiler.ops`).
OP = "ipu.relayout.default"
#: The loops permute_rows has around a block.
_LOOPS = 4


def loops(order: np.ndarray) -> list[tuple[int, int]] | None:
    """``order`` (the source row of each row read) as nested loops ``(count,
    step)``, the outermost first: the innermost is a block of consecutive
    rows (step 1). ``None`` when nested loops do not step through it."""
    found: list[tuple[int, int]] = []
    while order.size > 1:
        steps = np.diff(order)
        step = 1 if not found else int(steps[0])
        breaks = np.flatnonzero(steps != step)
        count = int(breaks[0]) + 1 if breaks.size else order.size
        if order.size % count:
            return None
        grid = order.reshape(-1, count)
        if (grid - grid[:, :1] != np.arange(count) * step).any():
            return None
        found.append((count, step))
        order = grid[:, 0]
    return found[::-1]


def row_order(params: Mapping[str, Any]) -> np.ndarray:
    """The source row of each row ``permute_rows`` writes: :func:`loops`' inverse."""
    order = np.arange(params["rows"]) + params["start"]
    for i in reversed(range(_LOOPS)):
        order = (np.arange(params[f"n{i}"])[:, None] * params[f"s{i}"] + order).ravel()
    return order


def origin(graph: Graph, selection: Selection, value: str) -> tuple[Claim, str, list[Node]] | None:
    """The claim whose output ``value`` is, through index-only ops: the
    claim, its output value, and the ops between (first applied first);
    ``None`` when the host, an input or a parameter makes it."""
    for source, path in storage.sources(graph, value):
        node = graph.producer(source)
        if node is None:
            return None
        last = selection.covered.get(node.name)
        if last is not None:
            claim = selection.claims[last]
            outputs = {b.value for v in claim.variants for b in v.match.outputs}
            return (claim, source, path) if source in outputs else None
    return None


def kept_rows(graph: Graph, value: str) -> tuple[str, np.ndarray, list[Node]] | None:
    """The cache of another plan (:attr:`~ipu_compiler.capture.Graph.shared`)
    ``value`` is, through index-only ops: the cache, its rows, the ops between."""
    path: list[Node] = []
    while (node := graph.producer(value)) is not None:
        if node.op not in storage.ALIAS_OPS:
            return None
        path.insert(0, node)
        value = node.args[0]
    rows = graph.shared.get(value)
    return None if rows is None else (value, rows, path)


def _source(
    graph: Graph, selection: Selection, chosen: Mapping[str, Variant], value: str | None
) -> tuple[str, np.ndarray, list[Node]] | None:
    """The value whose rows ``value`` is read from, those rows, and the
    index-only ops between: a step's result, or a cache."""
    if value is None:
        return None
    found = origin(graph, selection, value)
    if found is None:
        return kept_rows(graph, value)
    claim, source, path = found
    by = chosen[claim.last]
    out = next(o for o in by.match.outputs if o.value == source)
    return source, out.stored(graph, by.case), path


@dataclass(frozen=True, eq=False)
class Replay:
    """The index-only ops ``path`` as one op: what a node that copies their
    result's rows straight from their source's buffer computes."""

    path: tuple[Node, ...]

    @property
    def value(self) -> str:
        """The value it copies."""
        return self.path[-1].out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for node in self.path:
            x = node.target(x.contiguous(), *node.args[1:], **node.kwargs)
        return x.clone()


@dataclass(frozen=True)
class Copy:
    """One kernel step of a hand-over: ``run`` writes ``value`` in other rows,
    from ``value`` or (``path``: the index-only ops part of the copy) their source."""

    run: Variant
    value: str
    path: tuple[Node, ...] = ()


class Relayouts:
    """The kernel steps that rewrite a value's rows, each question once.
    A kernel whose own tables exceed ``hw``'s banks does not count: the
    fastest converter of a large map keeps most of it in scratch rows."""

    def __init__(self, registry: Any, fmt: str, hw: Hardware | None = None) -> None:
        self.registry, self.fmt, self.hw = registry, fmt, hw or Hardware()
        self._known: dict[tuple[object, ...], Variant | None] = {}
        self._fitting: dict[tuple[object, ...], bool] = {}

    def variant(self, shape: Sequence[int], have: np.ndarray, wanted: np.ndarray) -> Variant | None:
        """The cheapest kernel that reads a value of ``shape`` stored as
        ``have`` and writes it as ``wanted`` (its match names no value yet);
        ``None`` when none does."""
        key = (tuple(shape), _digest(have), _digest(wanted))
        if key not in self._known:
            self._known[key] = self._find(tuple(shape), have, wanted)
        return self._known[key]

    def steps(
        self, graph: Graph, source: str, path: Sequence[Node], stored: np.ndarray,
        wanted: np.ndarray,
    ) -> list[Copy] | None:  # fmt: skip
        """The kernels, one or two, that read ``source``, stored as ``stored``, and
        write what the index-only ops ``path`` make of it as ``wanted``;
        ``None`` when none do."""
        have = storage.in_place(graph, path, stored)
        found = self._one(graph, source, path, have, stored, wanted)
        if found is not None:
            return [found]
        value = path[-1].out if path else source
        shape = graph.values[value].shape
        if have is not None:
            for between in _between(have, wanted):
                first = self.variant(shape, have, between)
                second = None if first is None else self.variant(shape, between, wanted)
                if first is not None and second is not None:
                    return [Copy(first, value), Copy(second, value)]
        for k in range(1, len(path)):  # part of the ops in each copy
            middle = path[k - 1].out
            between = storage.lines(storage.index(graph.values[middle].shape))
            part = storage.in_place(graph, path[:k], stored)
            before = self._one(graph, source, path[:k], part, stored, between)
            after = before and self._picked(graph, middle, path[k:], between, wanted)
            if before and after:
                return [before, after]
        return None

    def _one(
        self, graph: Graph, source: str, path: Sequence[Node], have: np.ndarray | None,
        stored: np.ndarray, wanted: np.ndarray,
    ) -> Copy | None:  # fmt: skip
        """:meth:`steps`, by one kernel; ``have`` is ``stored`` through ``path`` in place."""
        value = path[-1].out if path else source
        found = None if have is None else self.variant(graph.values[value].shape, have, wanted)
        if found is not None:
            return Copy(found, value)
        return self._picked(graph, source, path, stored, wanted) if path else None

    def _picked(
        self, graph: Graph, source: str, path: Sequence[Node], stored: np.ndarray,
        wanted: np.ndarray,
    ) -> Copy | None:  # fmt: skip
        """:meth:`_one`, the ops ``path`` part of the copy."""
        ids = np.concatenate([[0], storage.elements(graph, path)])
        found = self.variant(graph.values[source].shape, stored, ids[wanted])
        if found is None or found.match.op not in PICKS:
            return None
        (y,) = found.match.outputs
        y = replace(y, view=partial(_laid, _written(found.match, wanted)))
        return Copy(
            replace(found, match=replace(found.match, outputs=(y,))), path[-1].out, tuple(path)
        )

    def cycles(
        self, graph: Graph, source: str, path: Sequence[Node], stored: np.ndarray,
        wanted: np.ndarray,
    ) -> float | None:  # fmt: skip
        """:meth:`steps`' predicted cycles; one an element for each without a
        model (more than any measured conversion of whole maps); ``None`` when
        no kernel does it."""
        found = self.steps(graph, source, path, stored, wanted)
        if found is None:
            return None
        unknown = float(np.count_nonzero(stored))
        return sum(unknown if c.run.cycles is None else c.run.cycles for c in found)

    def _find(self, shape: tuple[int, ...], have: np.ndarray, wanted: np.ndarray) -> Variant | None:
        found = []
        for match in _candidates(shape, have, wanted):
            for verdict in self.registry.accepting(match.op, format=self.fmt, **match.params):
                case = plan_case(verdict.kernel, verdict.params, self.fmt)
                (x,), (y,) = match.inputs, match.outputs
                reads = storage.kernel_storage(case, x.tensor, shape, x.view)
                if not storage.same(reads, have):
                    continue
                writes = storage.kernel_storage(case, y.tensor, shape, y.view)
                if storage.same(writes, wanted):
                    found.append(Variant(match, verdict, case))
        slowest = float("inf")
        found.sort(key=lambda v: slowest if v.cycles is None else v.cycles)
        # Last, and the fastest first: a case's tables replay its whole walk.
        return next((v for v in found if self._fits(v)), None)

    def _fits(self, variant: Variant) -> bool:
        case = variant.case
        key = (case.manifest.name, *sorted(case.params.items()))
        if key not in self._fitting:
            self._fitting[key] = own_banks(case, self.hw) <= self.hw.banks
        return self._fitting[key]


def _digest(rows: np.ndarray) -> tuple[tuple[int, ...], bytes]:
    """``rows`` as a key: a whole map's storage is megabytes, too much to keep."""
    return rows.shape, hashlib.sha256(np.ascontiguousarray(rows).data).digest()


def _candidates(shape: tuple[int, ...], have: np.ndarray, wanted: np.ndarray) -> list[Match]:
    return [
        *_permutations(have, wanted),
        *_regroupings(have, wanted),
        *_slices(have, wanted),
        *_transposes(have, wanted),
        *_conversions(shape),
    ]


def _permutations(have: np.ndarray, wanted: np.ndarray) -> list[Match]:
    """``permute_rows``, when nested loops step through ``have``'s rows as
    ``wanted`` takes them."""
    at = {row.tobytes(): i for i, row in enumerate(have)}
    order = np.array([at.get(row.tobytes(), -1) for row in wanted])
    if (order < 0).any():
        return []
    nest = loops(order)
    if nest is None or len(nest) > _LOOPS + 1:
        return []
    if not nest or nest[-1][1] != 1:  # a block of one row
        nest = [*nest, (1, 1)]
    if len(nest) > _LOOPS + 1:
        return []
    outer, (rows, _) = nest[:-1], nest[-1]
    outer = [(1, 0)] * (_LOOPS - len(outer)) + outer
    params: dict[str, Any] = {"rows": rows}
    params |= {f"n{i}": n for i, (n, _) in enumerate(outer)}
    params |= {f"s{i}": s for i, (_, s) in enumerate(outer)}
    label = f"{len(have)} rows in another order"
    if sorted(order) != list(range(len(have))):
        params |= {"start": int(order[0]), "source": len(have)}
        label = f"{len(order)} of {len(have)} rows, from row {order[0]}"
    return [
        _match("permute_rows", params, ("x", partial(storage.to_rows, storage=have)),
               ("y", partial(storage.to_rows, storage=wanted)), label)
    ]  # fmt: skip


def _joined(rows: np.ndarray, slots: int) -> np.ndarray | None:
    """``rows``, each a vector in its first lanes, ``slots`` of them a row;
    ``None`` when they are not, or do not fit."""
    width = int(np.count_nonzero(rows[0]))
    if not 1 <= width <= LANES // slots or rows[:, width:].any() or not rows[:, :width].all():
        return None
    full = np.pad(rows[:, :width], ((0, -len(rows) % slots), (0, 0))).reshape(-1, slots * width)
    return np.pad(full, ((0, 0), (0, LANES - slots * width)))


def _regroupings(have: np.ndarray, wanted: np.ndarray) -> list[Match]:
    """``regroup_rows``: several vectors a row <-> one a row."""
    for full, one, join in ((have, wanted, False), (wanted, have, True)):
        width = int(np.count_nonzero(one[0]))
        slots = int(np.count_nonzero(full[0])) // max(width, 1)
        if slots < 2 or not storage.same(_joined(one, slots), full):
            continue
        params = {"count": len(one), "width": width, "slots": slots, "join": join}
        sides = [("full", full, slots * width), ("rows", one, width)]
        (x, rows_x, wide_x), (y, rows_y, wide_y) = sides[::-1] if join else sides
        label = f"{len(one)} x {width}, {slots} a row " + ("joined" if join else "split")
        return [_match("regroup_rows", params, (f"x_{x}", partial(_lanes, rows_x, wide_x)),
                       (f"y_{y}", partial(_lanes, rows_y, wide_y)), label)]  # fmt: skip
    return []


def _slices(have: np.ndarray, wanted: np.ndarray) -> list[Match]:
    """``splice_lanes`` of one tensor: ``wanted``'s lines are a range of ``have``'s."""
    if np.count_nonzero(have) == np.count_nonzero(wanted):  # nothing dropped
        return []
    parts = {len(m): m for m in storage.matrices(wanted)}
    for full in storage.matrices(have):
        part = parts.get(len(full))
        if part is None:
            continue
        start = int(np.argmax(full[0] == part[0, 0]))
        take = part.shape[1]
        if not np.array_equal(full[:, start : start + take], part):
            continue
        params = {"rows": len(full), "c_a": full.shape[1], "start": start, "take": take}
        label = f"features {start} to {start + take} of {full.shape[1]}"
        return [_match("splice_lanes", params, ("a", partial(_laid, full)),
                       ("y", partial(_laid, part)), label)]  # fmt: skip
    return []


def _written(match: Match, wanted: np.ndarray) -> np.ndarray:
    """``wanted`` in the shape of the output of ``match``, one of :data:`PICKS`."""
    if match.op == "permute_rows":
        return wanted
    return next(m for m in storage.matrices(wanted) if len(m) == match.params["rows"])


def picked(op: str, p: Mapping[str, Any], have: np.ndarray) -> np.ndarray:
    """The rows a kernel of :data:`PICKS` run with ``p`` writes from the rows ``have``."""
    if op == "permute_rows":
        return have[row_order(p)]
    lines = have.reshape(p["rows"], -1)[:, p["start"] : p["start"] + p["take"]]
    return np.pad(lines, ((0, 0), (0, -p["take"] % LANES))).reshape(-1, LANES)


def _lanes(rows: np.ndarray, width: int, a: np.ndarray) -> np.ndarray:
    """``a`` laid out in ``rows``, the first ``width`` lanes."""
    return storage.to_rows(a, rows)[:, :width]


def _matrix(rows: np.ndarray, height: int, width: int) -> np.ndarray | None:
    """``rows`` as a ``[height, width]`` matrix, each of its rows from a lane 0."""
    if len(rows) != height * -(-width // LANES):
        return None
    dense = rows.reshape(height, -1)
    return None if dense[:, width:].any() or not dense[:, :width].all() else dense[:, :width]


def _transposes(have: np.ndarray, wanted: np.ndarray) -> list[Match]:
    """``cm_tm_convert``, for a matrix ``[A, B]`` read as its transpose: a map
    of one row of pixels without a pad ring, either way."""
    size = int(have.max())
    for a in _divisors(size):
        b = size // a
        x, y = _matrix(have, a, b), _matrix(wanted, b, a)
        if x is None or y is None or not np.array_equal(x.T, y):
            continue
        fixed = {"h": 1, "pad": 0, "stride": 1}
        return [
            _match("cm_tm_convert", fixed | {"channels": b, "w": a, "to_cm": True},
                   ("x_tm", partial(_laid, x[None])), ("y_cm", partial(_laid, y[:, None])),
                   f"[{a}, {b}] transposed"),
            _match("cm_tm_convert", fixed | {"channels": a, "w": b, "to_cm": False},
                   ("x_cm", partial(_laid, x[:, None])), ("y_tm", partial(_laid, y[None])),
                   f"[{a}, {b}] transposed"),
        ]  # fmt: skip
    return []


def _divisors(n: int) -> list[int]:
    """``n``'s divisors, the smallest first."""
    low = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return low + [n // d for d in reversed(low) if d * d != n]


def _laid(ids: np.ndarray, a: np.ndarray) -> np.ndarray:
    """``a``'s elements at ``ids`` (from 1, 0 none), in ``ids``' shape."""
    return storage.to_rows(a, ids)


def _between(have: np.ndarray, wanted: np.ndarray) -> Iterator[np.ndarray]:
    """The rows a first conversion of ``have`` can make that a second makes
    ``wanted`` of: its vectors joined (a head a row, then the token's heads
    transposed: a normalised key), or the vectors ``wanted`` joins."""
    for slots in range(2, LANES // max(int(np.count_nonzero(have[0])), 1) + 1):
        joined = _joined(have, slots)
        if joined is None:
            return
        if len(have) % slots == 0 and (
            _transposes(joined, wanted) or _permutations(joined, wanted)
        ):
            yield joined


def _conversions(shape: tuple[int, ...]) -> list[Match]:
    """``cm_tm_convert`` both ways, for a ``[1, C, H, W]`` map at each pad ring."""
    if len(shape) != 4 or shape[0] != 1:
        return []
    _, c, h, w = shape
    planes, pixels = ("x_cm", channel_major), ("y_tm", pixel_major)
    size = f"{c}x{h}x{w}"
    out = []
    for pad in RINGS:
        query = {"channels": c, "h": h, "w": w, "pad": pad, "stride": 1}
        out += [
            _match("cm_tm_convert", query | {"to_cm": False}, planes, pixels,
                   f"{size} to pixel-major"),
            _match("cm_tm_convert", query | {"to_cm": True}, ("x_tm", pixel_major),
                   ("y_cm", channel_major), f"{size} to channel-major, pad {pad}"),
        ]  # fmt: skip
    return out


def _match(op: str, params: dict[str, Any], x: Any, y: Any, label: str) -> Match:
    return Match(op, params, (), (Binding(x[0], None, x[1]),), (Binding(y[0], None, y[1]),), label)


def insert(
    graph: Graph, selection: Selection, chosen: Mapping[str, Variant], relayouts: Relayouts
) -> tuple[Graph, Selection, dict[str, Variant]]:
    """The graph, claims and chosen variants with a step before each reader
    that takes a value in rows another kernel can make of its producer's. A
    claim keeps its variants; its chosen one reads the converted value."""
    position = {n.name: i for i, n in enumerate(graph.nodes)}
    values, claims, runs = dict(graph.values), dict(selection.claims), dict(chosen)
    added: dict[str, tuple[int, list[Node]]] = {}  # a copy -> the first node reading it, its steps
    copied: dict[str, dict[str, str]] = {}  # a node -> the values it reads a copy of
    made: dict[tuple[object, ...], str] = {}  # (value, rows) -> the value stored so
    for last in sorted(chosen, key=position.__getitem__):
        variant = chosen[last]
        inputs = []
        for b in variant.match.inputs:
            found = _source(graph, selection, chosen, b.value)
            if b.value is None or found is None:
                inputs.append(b)
                continue
            source, stored, path = found
            wanted = b.stored(graph, variant.case)
            if storage.same(storage.in_place(graph, path, stored), wanted):
                inputs.append(b)
                continue
            key = (b.value, _digest(wanted))
            reading = [position[n] for n in variant.match.nodes if b.value in graph.node(n).reads]
            if key not in made:
                steps = relayouts.steps(graph, source, path, stored, wanted)
                if steps is None:  # the host repacks it
                    inputs.append(b)
                    continue
                read, chain = source if steps[0].path else steps[0].value, []
                for copy in steps:
                    name = f"{b.value}.relayout{len(claims) - len(selection.claims)}"
                    target = Replay(copy.path) if copy.path else op_overload(OP)
                    node = Node(name, OP, target, (ref(read),), name)
                    values[name] = replace(graph.values[copy.value], kind="node", data=None)
                    chain.append(node)
                    named = _named(copy.run, node, read)
                    claims[name], runs[name] = Claim((name,), name, (named,)), named
                    read = name
                made[key], added[read] = read, (position[last], chain)
            first, chain = added[made[key]]
            added[made[key]] = (min([first, *reading]), chain)
            inputs.append(replace(b, value=made[key]))
        if inputs != list(variant.match.inputs):
            runs[last] = replace(variant, match=replace(variant.match, inputs=tuple(inputs)))
            kept = {b.value for b in inputs}  # a value another input still reads as it was
            instead = {
                a.value: b.value
                for a, b in zip(variant.match.inputs, inputs, strict=True)
                if a.value is not None and b.value is not None and a.value not in kept
            }
            copied |= {n: instead for n in variant.match.nodes}
    before: dict[str, list[Node]] = defaultdict(list)
    for first, chain in added.values():
        before[graph.nodes[first].name] += chain
    nodes = [m for n in graph.nodes for m in (*before[n.name], n.reading(copied.get(n.name, {})))]
    covered = selection.covered | {name: name for name in claims.keys() - selection.claims}
    grown = replace(selection, claims=claims, covered=covered)
    relaid = replace(graph, values=values, nodes=nodes)
    return _without_unread_aliases(relaid), grown, runs


def _without_unread_aliases(graph: Graph) -> Graph:
    """``graph`` without the index-only ops a copy took the place of."""
    kept: list[Node] = []
    read = set(graph.results)
    for node in reversed(graph.nodes):
        if node.op in storage.ALIAS_OPS and node.out not in read:
            continue
        kept.append(node)
        read |= set(node.reads)
    nodes = kept[::-1]
    live = {v for n in nodes for v in (n.out, *n.reads)} | graph.given | graph.results
    return replace(graph, nodes=nodes, values={k: v for k, v in graph.values.items() if k in live})


def _named(step: Variant, node: Node, value: str) -> Variant:
    """``step`` as ``node``'s: it reads ``value`` and writes the node's result."""
    (x,), (y,) = step.match.inputs, step.match.outputs
    match = replace(step.match, nodes=(node.name,), inputs=(replace(x, value=value),),
                    outputs=(replace(y, value=node.out),))  # fmt: skip
    return replace(step, match=match)
