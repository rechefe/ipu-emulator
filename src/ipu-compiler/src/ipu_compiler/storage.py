"""Where a tensor's elements sit in XMEM rows, as data.

A tensor's *storage* is a ``(rows, 128)`` integer array: slot ``[r, l]``
holds element ``id - 1`` of the tensor (its flat, row-major index), or ``0``
for a padding lane. Everything the compiler asks about layout is a question
about these arrays, answered by computing them on index tensors, never by a
table of op names:

* What a kernel reads or writes: its pack transform applied to the index
  tensor, through the binding's view (:func:`kernel_storage`): the harness's
  own ``to_rows``, so the answer is the kernel's, not a copy of it.
* Whether an index-only op (view, reshape, select, slice, permute, squeeze,
  unsqueeze, ...) moves data (:func:`alias_rows`): apply the op itself to the
  index tensor of its input; it moves nothing iff the elements it keeps are a
  contiguous block of the input's rows, padding included. Then its result is
  those rows, at an offset: an *alias*, no kernel and no copy.
* Whether a consumer reads a producer's rows in place: their storages are
  equal (:func:`same`).
* Whether a concatenation copies whole rows (:func:`blocks`): no row its
  consumer reads holds elements of two inputs, and the inputs' rows come in
  equal groups (one block an input, or a block of each for every token).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch

from ipu_compiler.capture import Graph, Node
from ipu_harness.packing import transform_for
from ipu_harness.params import CasePlan
from ipu_isa.geometry import LANES

__all__ = [
    "ALIAS_OPS", "Held", "alias_rows", "blocks", "elements", "in_place", "index", "kernel_storage",
    "lines", "matrices", "once", "same", "sources", "through", "to_tensor",
]  # fmt: skip

Storage = np.ndarray

#: Ops that only re-index their first input: free when their result is rows
#: of it (:func:`alias_rows`).
ALIAS_OPS = frozenset(
    {
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.select.int",
        "aten.slice.Tensor",
        "aten.as_strided.default",
        "aten.permute.default",
        "aten.transpose.int",
        "aten.t.default",
        "aten.unsqueeze.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.expand.default",
        "aten.clone.default",
        "aten.alias.default",
        "aten.detach.default",
        "aten.contiguous.default",
    }
)


def index(shape: Sequence[int]) -> np.ndarray:
    """``1 .. numel`` in ``shape`` (float64: every id below 2**53 is exact)."""
    n = int(np.prod(shape, dtype=np.int64))
    return np.arange(1, n + 1, dtype=np.float64).reshape(tuple(shape))


def kernel_storage(
    plan: CasePlan, tensor: str, shape: Sequence[int], view: Callable[[np.ndarray], np.ndarray]
) -> Storage:
    """The rows kernel ``plan`` keeps its ``tensor`` in, when that tensor is
    ``view`` of a value of ``shape``: the pack transform on the index tensor."""
    decl = plan.manifest.tensors[tensor]
    logical = np.asarray(view(index(shape)), dtype=np.float64)
    rows = transform_for(decl, plan).to_rows(logical, plan)
    return np.rint(np.asarray(rows, dtype=np.float64)).astype(np.int64).reshape(-1, LANES)


#: Equal storages met so far, by shape and digest (:func:`once`).
Held = dict[tuple[tuple[int, ...], bytes], Storage]


def once(held: Held, rows: Storage) -> Storage:
    """``rows``, or the equal array already in ``held``: identical layers keep
    their values in identical rows, each megabytes."""
    key = rows.shape, hashlib.sha256(np.ascontiguousarray(rows).data).digest()
    return held.setdefault(key, rows)


def same(a: Storage | None, b: Storage | None) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool((a == b).all())


def alias_rows(
    op: Callable[..., Any],
    args: Sequence[Any],
    kwargs: dict[str, Any],
    source_shape: Sequence[int],
    source: Storage,
) -> tuple[int, Storage] | None:
    """``(first_row, storage)`` of ``op(source, *args)`` when it is rows of
    ``source`` read in place; ``None`` when the op moves data.

    ``args`` and ``kwargs`` are the op's other arguments; the index tensor
    goes first.
    """
    try:
        out = op(torch.from_numpy(index(source_shape)), *args, **kwargs)
    except (RuntimeError, TypeError, ValueError, IndexError):
        return None
    ids = np.rint(out.detach().contiguous().numpy()).astype(np.int64).ravel()
    ordered = np.sort(ids)  # far faster than np.unique on a whole map
    if ids.size == 0 or ordered[0] < 1 or (ordered[1:] == ordered[:-1]).any():
        return None  # duplicated elements (an expand) are not a view of rows
    holds = np.isin(source, ids).any(axis=1)
    rows = np.flatnonzero(holds)
    first, last = int(rows[0]), int(rows[-1]) + 1
    block = source[first:last]
    if int((block > 0).sum()) != ids.size or not np.isin(block[block > 0], ids).all():
        return None  # the block holds elements the op drops: not a block of its own
    position = np.zeros(int(source.max()) + 1, dtype=np.int64)
    position[ids] = np.arange(1, ids.size + 1)
    return first, np.where(block > 0, position[np.maximum(block, 0)], 0)


def sources(graph: Graph, value: str) -> Iterator[tuple[str, list[Node]]]:
    """``value``, then each value it is of through index-only ops, the nearest
    first: each with the ops from it to ``value``, first applied first."""
    path: list[Node] = []
    while True:
        yield value, path
        node = graph.producer(value)
        if node is None or node.op not in ALIAS_OPS:
            return
        path = [node, *path]
        value = node.args[0]


def through(graph: Graph, node: Node, source: Storage) -> tuple[int, Storage] | None:
    """:func:`alias_rows` of the index-only op ``node``, its input stored as ``source``."""
    shape = graph.values[node.args[0]].shape
    return alias_rows(node.target, list(node.args[1:]), dict(node.kwargs), shape, source)


def in_place(graph: Graph, path: Sequence[Node], source: Storage) -> Storage | None:
    """``source`` (a value's storage) through the index-only ops ``path``;
    ``None`` when one of them moves data, or the result starts past the
    buffer's first row (a table starts at its buffer's first bank)."""
    first = 0
    for node in path:
        found = through(graph, node, source)
        if found is None:
            return None
        first += found[0]
        source = found[1]
    return source if first == 0 else None


def elements(graph: Graph, path: Sequence[Node]) -> np.ndarray:
    """The source's element (its id) each element of ``path``'s result is, flat."""
    ids = torch.from_numpy(index(graph.values[path[0].args[0]].shape))
    for node in path:
        ids = node.target(ids, *node.args[1:], **node.kwargs).contiguous()
    return np.rint(ids.numpy()).astype(np.int64).ravel()


def blocks(
    wanted: Storage, parts: Sequence[np.ndarray]
) -> tuple[int, list[tuple[int, Storage]]] | None:
    """For a concatenation read as ``wanted`` (ids of the result): how many
    equal groups its rows fall in, each a block of rows of every input, and
    each input as ``(first_row, storage)``, its first row in ``wanted`` and
    all its rows in order. ``None`` when a row mixes two inputs or holds
    none, or the groups differ.

    ``parts`` are the inputs' elements as ids of the result (the
    concatenation of the index tensors, split back).
    """
    owner = np.zeros(int(wanted.max()) + 1, dtype=np.int64)  # id -> its input, from 1
    position = np.zeros_like(owner)  # id -> its element of that input, from 1
    for i, ids in enumerate(parts, 1):
        flat = ids.ravel().astype(np.int64)
        owner[flat], position[flat] = i, np.arange(1, flat.size + 1)
    of = owner[wanted]
    row = of.max(axis=1)  # each row's input
    if (row == 0).any() or ((of != 0) & (of != row[:, None])).any():
        return None
    starts = np.flatnonzero(np.diff(row, prepend=0))
    if starts.size % len(parts):
        return None
    runs = np.stack([row[starts], np.diff(starts, append=row.size)], axis=1)
    grouped = runs.reshape(-1, len(parts), 2)
    if (grouped != grouped[0]).any() or np.unique(grouped[0, :, 0]).size != len(parts):
        return None
    laid = position[wanted]
    found = [np.flatnonzero(row == i) for i in range(1, len(parts) + 1)]
    return len(grouped), [(int(rows[0]), laid[rows]) for rows in found]


def lines(ids: np.ndarray) -> Storage:
    """``ids`` with the last axis in the lanes, each line of them from a lane 0 on."""
    rows = ids.reshape(-1, ids.shape[-1] if ids.ndim else 1)
    padded = np.pad(rows, ((0, 0), (0, -rows.shape[1] % LANES)))
    return np.rint(padded).astype(np.int64).reshape(-1, LANES)


def matrices(rows: Storage) -> Iterator[np.ndarray]:
    """``rows`` as a matrix with each line from a lane 0 on and only padding
    after it, every way to cut them into lines; the most lines first."""
    for tiles in (n for n in range(1, len(rows) + 1) if len(rows) % n == 0):
        dense = rows.reshape(-1, tiles * LANES)
        width = int(np.count_nonzero(dense[0]))
        if width > (tiles - 1) * LANES and dense[:, :width].all() and not dense[:, width:].any():
            yield dense[:, :width]


def to_tensor(rows: np.ndarray, storage: Storage, shape: Sequence[int]) -> np.ndarray:
    """The tensor of ``shape`` that ``rows`` (``(r, 128)`` values) hold in ``storage``."""
    flat = np.zeros(int(np.prod(shape, dtype=np.int64)), dtype=np.float64)
    held = storage > 0
    flat[storage[held] - 1] = np.asarray(rows, dtype=np.float64).reshape(storage.shape)[held]
    return flat.reshape(tuple(shape))


def to_rows(values: np.ndarray, storage: Storage) -> np.ndarray:
    """``values`` laid out in ``storage``: ``(rows, 128)``, padding lanes zero."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    out = np.zeros(storage.shape, dtype=np.float64)
    held = storage > 0
    out[held] = flat[storage[held] - 1]
    return out
