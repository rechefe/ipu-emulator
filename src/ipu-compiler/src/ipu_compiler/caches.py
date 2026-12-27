"""Updates of a cache along its length axis, as one op.

A module writes its new keys and values into a buffer or an input it was given
(``k.index_copy_(2, position, new)``, ``k[:, :, position] = new``,
``k[:, :, :n] = new``). ``torch.export`` returns the written tensor as a new
value (``index_put``, or ``slice_scatter`` of a ``copy``), which would copy the
cache. :func:`cache_writes` makes each one ``ipu.cache_write(cache, new, at,
dim)``: the same value, which a kernel makes by writing ``new`` into the
cache's own rows (:func:`ipu_compiler.patterns.linear.cache_append`).

Only the whole update of a tensor the module mutates is one: an ``index_put``
elsewhere stays as it is, for the host. Writing every place at once
(``k.copy_(new)``, exported as a ``copy`` or with ``new`` itself as the new value) is
one too, along the axis before the last (a cache is ``[.., heads, places,
head dim]``), where ``new`` does not depend on what the cache held.

Another plan's caches (a prompt's, read by an action expert that writes none of
them, or only some) are known by name: :func:`shared` marks those this graph
only reads, with the rows the other plan keeps them in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import torch

import ipu_compiler.ops  # noqa: F401 -- registers torch.ops.ipu.*
from ipu_compiler.capture import Graph, Node, Value, ref
from ipu_compiler.positions import CACHE_WRITE
from ipu_compiler.units import Placed

__all__ = ["cache_writes", "shared"]

_PUT, _SCATTER = "aten.index_put.default", "aten.slice_scatter.default"
_COPY = "aten.copy.default"


def cache_writes(graph: Graph) -> Graph:
    """``graph`` with each update of a mutated tensor along one axis as ``ipu.cache_write``."""
    nodes: list[Node] = []
    values = dict(graph.values)
    updates = {new: name for name, new in graph.mutated.items()}
    for node in graph.nodes:
        cache = updates.get(node.out)
        found = None
        if cache is not None and node.args and node.args[0] == cache and values[cache].floating:
            if node.op == _PUT:
                found = _put(node, values)
            else:
                found = _copied(node, values) or _scatter(graph, node, values)
        if cache is None or found is None:
            nodes.append(node)
            continue
        new, at, dim = found
        shape = list(values[cache].shape)
        shape[dim] = values[at].numel
        if values[new].shape != tuple(shape):  # leading axes of 1 the update left out
            name = f"{node.out}.new"
            values[name] = replace(values[new], name=name, kind="node", shape=tuple(shape))
            view = torch.ops.aten.view.default
            nodes.append(Node(name, "aten.view.default", view, (ref(new), shape), name))
            new = name
        write = torch.ops.ipu.cache_write.default
        args = (ref(cache), ref(new), ref(at), dim)
        nodes.append(Node(node.name, CACHE_WRITE, write, args, node.out, scope=node.scope))
    mutated = {}
    for cache, new in graph.mutated.items():
        mutated[cache] = new
        if _overwritten(graph, cache, new):
            written = f"{cache}.written"
            at, dim = _every_place(values, cache, written)
            values[written] = replace(values[new], name=written)
            args = (ref(cache), ref(new), ref(at), dim)
            write = torch.ops.ipu.cache_write.default
            nodes.append(Node(written, CACHE_WRITE, write, args, written))
            mutated[cache] = written
    if nodes == graph.nodes:
        return graph
    return replace(graph, nodes=nodes, values=values, mutated=mutated).pruned()


def _copied(node: Node, values: dict[str, Value]) -> tuple[str, str, int] | None:
    """``(new, at, axis)`` of ``cache[:, .., :] = new``, a slice of every place."""
    if node.op != _COPY:
        return None
    cache, new = str(node.args[0]), str(node.args[1])
    if len(values[cache].shape) < 3 or values[new].shape != values[cache].shape:
        return None
    return (new, *_every_place(values, cache, node.out)) if values[new].floating else None


def _every_place(values: dict[str, Value], cache: str, written: str) -> tuple[str, int]:
    """All the places of ``cache``, a constant added to ``values``, and their axis."""
    at, dim = f"{written}.at", len(values[cache].shape) - 2
    places = np.arange(values[cache].shape[dim], dtype=np.int64)
    values[at] = Value(at, places.shape, "const", places, dtype=torch.int64)
    return at, dim


def _overwritten(graph: Graph, cache: str, new: str) -> bool:
    """Whether the module writes every place of ``cache``: ``new`` is computed
    from anything but what it held."""
    held, made = graph.values[cache], graph.values[new]
    if len(held.shape) < 3 or not held.floating or not made.floating or made.kind != "node":
        return False
    seen, front = {new}, [new]
    while front:
        node = graph.producer(front.pop())
        fresh = set(node.reads) - seen if node is not None else set()
        seen |= fresh
        front += fresh
    return cache not in seen and held.shape == made.shape


def _put(node: Node, values: dict[str, Value]) -> tuple[str, str, int] | None:
    """``(new, at, axis)`` of ``cache[:, .., at] = new``, one axis indexed."""
    a = node.arguments()
    indexed = [(d, i) for d, i in enumerate(a["indices"]) if i is not None]
    if len(indexed) != 1 or a["accumulate"]:
        return None
    ((dim, at),) = indexed
    if values[at].dtype not in (torch.int64, torch.int32) or len(values[at].shape) != 1:
        return None
    new = str(a["values"])
    return (new, at, dim) if _fits(values, a["self"], new, dim, values[at].numel) else None


def _scatter(graph: Graph, node: Node, values: dict[str, Value]) -> tuple[str, str, int] | None:
    """``(new, at, axis)`` of ``cache[:, .., start:end] = new``."""
    if node.op != _SCATTER:
        return None
    a = node.arguments()
    cache, new, dim, step = str(a["self"]), str(a["src"]), a["dim"], a["step"]
    copy = graph.producer(new)
    if copy is not None and copy.op == _COPY:  # copy(cache[start:end], new)
        new = str(copy.args[1])
    length = values[cache].shape[dim]
    places = np.arange(length, dtype=np.int64)[a["start"] : a["end"] : step]
    dim %= len(values[cache].shape)
    if step != 1 or not places.size or not _fits(values, cache, new, dim, places.size):
        return None
    at = f"{node.out}.at"
    values[at] = Value(at, places.shape, "const", places, dtype=torch.int64)
    return new, at, dim


def shared(graph: Graph, kept: Mapping[str, tuple[tuple[int, ...], Placed | None]]) -> Graph:
    """``graph`` with what ``kept`` (another plan's state, by its name in the
    module: :meth:`ipu_compiler.units.Plan.known`) names and it only reads as
    :attr:`~ipu_compiler.capture.Graph.shared` inputs: a buffer among them is
    no constant, its contents are the other plan's.

    Raises:
        ValueError: It reads or writes none of them, or one in another shape.
    """
    values, initial = dict(graph.values), dict(graph.initial)
    found: dict[str, np.ndarray | None] = {}
    names = {v.target or n: n for n, v in values.items() if v.kind != "node"}
    if not names.keys() & kept.keys():
        raise ValueError(
            f"the module has no input and no buffer of the names the other plan keeps: "
            f"{sorted(kept)}"
        )
    for name in (n for n in kept if n in names):  # the other plan's order
        value, (shape, at) = values[names[name]], kept[name]
        if value.shape != shape:
            raise ValueError(
                f"{name} is {list(shape)} in the other plan, {list(value.shape)} in this module"
            )
        if value.name in graph.mutated:
            continue
        if value.data is not None:
            initial[value.name] = value.data
            values[value.name] = replace(value, kind="input", data=None)
        found[value.name] = None if at is None else at.storage
    return replace(graph, values=values, initial=initial, shared=found)


def _fits(values: dict[str, Value], cache: Any, new: str, dim: int, count: int) -> bool:
    """Whether ``new`` has a value for each place written (nothing is broadcast)."""
    shape = list(values[cache].shape)
    shape[dim] = count
    given = values[new].shape
    return values[new].floating and (1,) * (len(shape) - len(given)) + given == tuple(shape)
