"""Concatenation as a kernel step: a kernel copies two tables into a third,
``concat`` one after the other, ``concat_groups`` in alternating blocks of rows,
``splice_lanes`` in the lanes of each row.

A table starts at its buffer's first bank (the hardware's rule), so two
producers never write slices of one buffer: ``cat((a, b), dim)`` is a step that
reads ``a`` and ``b`` as tables of their own and writes the result. The first two
copy whole rows and never look inside one, so they serve any storage the
result is read in where no row holds elements of both parts
(:func:`ipu_compiler.storage.blocks`): channels of a channel-major tensor
(a block each), channels of time-major rows when the first part's are a
multiple of 128 (a block each for every step). Where a row holds elements of
both (narrow channels side by side), ``splice_lanes`` writes the two parts of
each line at any lane.

Which storage is a question of the result's readers, not of the
concatenation: :func:`candidates` takes the storages the readers' variants read
it in (selection collects them, :func:`reads`) and offers one candidate each.
Layout then chooses among them like any other claim's variants.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ipu_compiler import storage
from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.conv2d import RINGS
from ipu_compiler.patterns.core import Binding, Match, Reject, View, laid, token_orders
from ipu_harness.params import CasePlan

__all__ = ["CAT", "OPS", "candidates", "planes", "reads"]

CAT = "aten.cat.default"
#: The registry ops a concatenation queries.
OPS = ("concat", "concat_groups", "splice_lanes")


def reads(graph: Graph, match: Match, case: CasePlan, value: str) -> np.ndarray | None:
    """The one storage a kernel (``match`` run by ``case``) reads ``value`` in;
    ``None`` when it does not read it, or reads it in two storages."""
    found = [b.stored(graph, case) for b in match.inputs if b.value == value]
    if not found or any(not storage.same(found[0], f) for f in found[1:]):
        return None
    return found[0]


def candidates(graph: Graph, node: Node, storages: Sequence[np.ndarray]) -> list[Match] | Reject:
    """A candidate for each of ``storages`` (the result's rows as a reader
    takes them) that holds the two parts in blocks of rows."""
    arguments = node.arguments()
    dim = int(arguments["dim"])
    parts = [v for v in arguments["tensors"] if 0 not in graph.values[v].shape]
    if len(parts) != 2:
        return Reject(f"the concat kernel takes two parts, not {len(parts)}")
    shape = graph.values[node.out].shape
    sizes = [graph.values[v].shape[dim] for v in parts]
    ids = np.split(storage.index(shape), np.cumsum(sizes)[:-1], axis=dim)
    found: list[Match] = []
    if all(storage.blocks(s, ids) is None and _seam(s, ids) is None for s in storages):
        # none a kernel writes: it writes the natural one, and another converts it
        storages = [_tokens(shape, order) for order in token_orders(shape)]
        if len(shape) == 4 and shape[0] == 1:
            storages += [planes(shape, ring) for ring in RINGS]
    for wanted in storages:
        held = storage.blocks(wanted, ids)
        if held is None:
            found += _spliced(node, parts, ids, wanted)
            continue
        groups, slots = held
        first, second = sorted(range(2), key=lambda i: slots[i][0])
        rows_a, rows_b = slots[first][1], slots[second][1]
        ra, rb = len(rows_a) // groups, len(rows_b) // groups
        single = groups == 1
        params = {"c_a": ra, "c_b": rb, "h": 1, "w": 1}
        found.append(
            Match(
                "concat" if single else "concat_groups",
                params if single else {"groups": groups, "rows_a": ra, "rows_b": rb},
                (node.name,),
                (
                    Binding("a", parts[first], laid(rows_a)),
                    Binding("b", parts[second], laid(rows_b)),
                ),
                (Binding("y", node.out, laid(wanted)),),
                f"concat {ra} + {rb} rows" + ("" if single else f" x{groups}"),
            )
        )
    if not found:
        return Reject(
            "no reader takes it one part after the other, by rows or in each line of them"
        )
    return found


def _seam(
    wanted: np.ndarray, ids: Sequence[np.ndarray]
) -> tuple[tuple[int, int], np.ndarray, int] | None:
    """The two parts side by side in each line of ``wanted``: their order, the
    lines (:func:`ipu_compiler.storage.matrices`) and the lane the second starts at."""
    for lines in storage.matrices(wanted):
        of_first = np.isin(lines, ids[0])
        order = (0, 1) if of_first[0, 0] else (1, 0)
        ahead = of_first if order[0] == 0 else ~of_first
        cut = int(np.count_nonzero(ahead[0]))
        if cut < lines.shape[1] and ahead[:, :cut].all() and not ahead[:, cut:].any():
            return order, lines, cut
    return None


def _spliced(
    node: Node, parts: Sequence[str], ids: Sequence[np.ndarray], wanted: np.ndarray
) -> list[Match]:
    """``splice_lanes``, for a row that holds elements of both parts."""
    seam = _seam(wanted, ids)
    if seam is None:
        return []
    order, lines, cut = seam
    sides = []
    for i, held in zip(order, (lines[:, :cut], lines[:, cut:]), strict=True):
        position = np.zeros(int(lines.max()) + 1, dtype=np.int64)  # id -> its element of the part
        position[ids[i].ravel().astype(np.int64)] = np.arange(1, ids[i].size + 1)
        sides.append(position[held])
    a, b = sides
    params = {
        "rows": len(lines),
        "c_a": cut,
        "start": 0,
        "take": cut,
        "c_b": b.shape[1],
        "join": True,
    }
    return [
        Match(
            "splice_lanes",
            params,
            (node.name,),
            (Binding("a", parts[order[0]], laid(a)), Binding("b", parts[order[1]], laid(b))),
            (Binding("y", node.out, laid(lines)),),
            f"concat {cut} + {b.shape[1]} features x{len(lines)}",
        )
    ]


def planes(shape: tuple[int, ...], ring: int) -> np.ndarray:
    """The rows of a ``[1, C, H, W]`` map, channel-major with a zero ring: each
    channel's plane from a lane 0 on, ``ring`` columns before each image row."""
    _, c, h, w = shape
    padded = np.pad(storage.index(shape)[0], ((0, 0), (ring, ring), (ring, 0)))
    return storage.lines(padded.reshape(c, -1))


def _tokens(shape: tuple[int, ...], order: tuple[View, int, int]) -> np.ndarray:
    """The rows of a value of ``shape``, a token's (or pixel's) features side by side."""
    view, tokens, features = order
    return storage.lines(np.asarray(view(storage.index(shape))).reshape(tokens, features))
