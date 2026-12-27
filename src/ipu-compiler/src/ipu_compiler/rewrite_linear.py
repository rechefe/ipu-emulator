"""Legalisation's rules for Linears and index ops: products and parts as
Linears, a fused Linear split by its readers, slices and concatenations
(:mod:`ipu_compiler.rewrite` has the order and describes each).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import torch

from ipu_compiler.capture import Graph, Node, Value, ref
from ipu_compiler.patterns import ACT
from ipu_compiler.patterns.core import INPUT_ACTS, sole
from ipu_compiler.rewrite_common import LINEAR, alias_ids, host_made, rebuild
from ipu_compiler.storage import ALIAS_OPS
from ipu_isa.geometry import LANES

__all__ = [
    "select_to_slices",
    "pair_concatenations",
    "product_to_linear",
    "unflatten_linear",
    "linear_of_parts",
    "split_to_slices",
    "split_linear",
]

_MM = "aten.mm.default"
_ADDMM = "aten.addmm.default"
_SPLIT = "aten.split_with_sizes.default"
#: The slices an ``index_select`` becomes, at most.
_RUNS = 4


def select_to_slices(graph: Graph) -> Graph:
    """Each ``index_select`` by constant indices in at most :data:`_RUNS` runs of
    following ones (a roll) as the concatenation of its slices."""
    nodes: list[Node] = []
    values = dict(graph.values)
    aten = torch.ops.aten
    for node in graph.nodes:
        a = node.arguments() if node.op == "aten.index_select.default" else None
        chosen = None if a is None else values[a["index"]].data
        if a is None or chosen is None or chosen.size == 0:
            nodes.append(node)
            continue
        at = chosen.astype(np.int64).ravel()
        runs = np.split(at, np.flatnonzero(np.diff(at) != 1) + 1)
        if len(runs) > _RUNS:
            nodes.append(node)
            continue
        parts = []
        for i, run in enumerate(runs):
            part = f"{node.out}.run{i}"
            size = list(values[node.out].shape)
            size[a["dim"]] = len(run)
            values[part] = replace(values[node.out], name=part, shape=tuple(size))
            args = (ref(a["self"]), a["dim"], int(run[0]), int(run[-1]) + 1)
            nodes.append(Node(part, "aten.slice.Tensor", aten.slice.Tensor, args, part))
            parts.append(ref(part))
        nodes.append(Node(node.name, "aten.cat.default", aten.cat.default, (parts, a["dim"]),
                          node.out, scope=node.scope))  # fmt: skip
    return rebuild(graph, nodes, values)


def pair_concatenations(graph: Graph) -> Graph:
    """Each concatenation of three parts or more as concatenations of two."""
    nodes: list[Node] = []
    values = dict(graph.values)
    cat = torch.ops.aten.cat.default
    for node in graph.nodes:
        parts = [] if node.op != "aten.cat.default" else node.arguments()["tensors"]
        parts = [p for p in parts if 0 not in values[p].shape]
        if len(parts) < 3:
            nodes.append(node)
            continue
        dim, first = node.arguments()["dim"], parts[0]
        for i, part in enumerate(parts[1:], 1):
            out = node.out if i == len(parts) - 1 else f"{node.out}.first{i + 1}"
            shape = list(values[first].shape)
            shape[dim] += values[part].shape[dim]
            values[out] = replace(values[node.out], name=out, shape=tuple(shape))
            args = ([ref(first), ref(part)], dim)
            nodes.append(Node(out, node.op, cat, args, out, scope=node.scope))
            first = out
    return rebuild(graph, nodes, values)


def product_to_linear(graph: Graph) -> Graph:
    """Each ``x @ W`` (``mm``) and ``b + x @ W`` (``addmm``) with ``W`` and
    ``b`` constants, ``b`` one element a column of ``W``, as the Linear of
    ``W^T`` and ``b``."""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        made = _as_linear(graph, node, values) if node.op in (_MM, _ADDMM) else None
        nodes.append(made if made is not None else node)
    return rebuild(graph, nodes, values)


def _as_linear(graph: Graph, node: Node, values: dict[str, Value]) -> Node | None:
    a = node.arguments()
    if node.op == _MM:
        x, weight, bias = a["self"], a["mat2"], None
    else:
        x, weight, bias = a["mat1"], a["mat2"], a["self"]
        if (a["alpha"], a["beta"]) != (1, 1):
            return None
        b = graph.values[bias]
        if b.data is None or b.shape != graph.values[weight].shape[1:]:
            return None
    w = graph.values[weight]
    if w.data is None:
        return None
    name = f"{weight}.t"
    target = f"{w.target}.T" if w.target else ""
    values[name] = Value(name, w.shape[::-1], w.kind, np.ascontiguousarray(w.data.T), target)
    args = (ref(x), ref(name), None if bias is None else ref(bias))
    return Node(node.name, LINEAR, torch.ops.aten.linear.default, args, node.out, scope=node.scope)


_VIEWS = frozenset({"aten.view.default", "aten._unsafe_view.default", "aten.reshape.default"})


def unflatten_linear(graph: Graph) -> Graph:
    """Each ``view(linear(view(x)))`` that splits the Linear's tokens into
    leading axes as ``linear(x)`` with those axes (``x`` viewed so, if it is not)."""
    nodes: list[Node] = []
    values = dict(graph.values)
    restored: set[str] = set()  # the views back, each now its Linear
    for node in graph.nodes:
        back = _view_back(graph, node) if node.op == LINEAR else None
        if back is not None:
            source = graph.node(node.args[0]).args[0]
            shape = (*values[back.out].shape[:-1], values[node.args[0]].shape[-1])
            if values[source].shape != shape:
                made = f"{back.out}.tokens"
                values[made] = Value(made, shape, "node", dtype=values[source].dtype)
                nodes.append(Node(made, "aten.view.default", torch.ops.aten.view.default,
                                  (source, list(shape)), made, scope=node.scope))  # fmt: skip
                source = ref(made)
            node = replace(node, name=back.name, out=back.out, args=(source, *node.args[1:]))
            restored.add(back.name)
        elif node.name in restored:
            continue
        nodes.append(node)
    return replace(graph, values=values, nodes=nodes).pruned() if restored else graph


def _view_back(graph: Graph, linear: Node) -> Node | None:
    """The view that alone reads ``linear``, whose input a view flattened, and
    gives its tokens more leading axes."""
    flat, back = graph.producer(linear.args[0]), sole(graph, linear.out)
    if flat is None or back is None or flat.op not in _VIEWS or back.op not in _VIEWS:
        return None
    made, split = graph.values[linear.out].shape, graph.values[back.out].shape
    return back if len(split) > len(made) and split[-1] == made[-1] else None


def linear_of_parts(graph: Graph) -> Graph:
    """Each Linear that alone reads ``cat(parts, -1)``, a part past the first
    starting within a row of 128, as ``W_1 p_1 + (W_2 p_2 + b)``."""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        parts = _parts(graph, node) if node.op == LINEAR else None
        if parts is None:
            nodes.append(node)
            continue
        a = node.arguments()
        weight, start = values[a["weight"]], 0
        terms: list[str] = []
        assert weight.data is not None
        for part in parts:
            width = values[part].shape[-1]
            w = f"{weight.name}.{start}_{start + width}"
            data = np.ascontiguousarray(weight.data[:, start : start + width])
            values[w] = replace(weight, name=w, shape=data.shape, data=data)
            term = f"{node.out}.part{len(terms)}"
            values[term] = replace(values[node.out], name=term)
            bias = a["bias"] if part == parts[-1] and a["bias"] is not None else None
            args = (ref(part), ref(w), None if bias is None else ref(bias))
            nodes.append(replace(node, name=term, out=term, args=args))
            terms.append(term)
            start += width
        total = terms.pop()
        while terms:
            out = f"{node.out}.sum{len(terms)}" if len(terms) > 1 else node.out
            values[out] = replace(values[node.out], name=out)
            add = torch.ops.aten.add.Tensor
            nodes.append(Node(out, "aten.add.Tensor", add, (ref(terms.pop()), ref(total)), out,
                              scope=node.scope))  # fmt: skip
            total = out
    return rebuild(graph, nodes, values).pruned()


def _parts(graph: Graph, linear: Node) -> list[str] | None:
    """What ``linear``'s input concatenates, if :func:`linear_of_parts` splits it."""
    a = linear.arguments()
    cat = graph.producer(a["input"])
    if cat is None or cat.op != "aten.cat.default" or sole(graph, cat.out) is None:
        return None
    given = cat.arguments()
    parts, axes = list(given["tensors"]), len(graph.values[cat.out].shape)
    if graph.values[a["weight"]].data is None or given["dim"] % axes != axes - 1 or axes < 2:
        return None
    if len(set(parts)) != len(parts) or len(parts) < 2:
        return None
    if any(graph.values[p].data is not None or not graph.values[p].floating for p in parts):
        return None
    if all(host_made(graph, p) for p in parts):
        return None  # the host writes them joined at no more cost
    starts = np.cumsum([graph.values[p].shape[-1] for p in parts])[:-1]
    return parts if (starts % LANES).any() else None


def split_to_slices(graph: Graph) -> Graph:
    """Each part a ``split_with_sizes`` node takes as ``slice``."""
    nodes = [_as_slice(n) if n.op == _SPLIT and n.item is not None else n for n in graph.nodes]
    return rebuild(graph, nodes, dict(graph.values))


def _as_slice(node: Node) -> Node:
    a, item = node.arguments(), node.item
    assert item is not None
    start = sum(a["split_sizes"][:item])
    args = (ref(a["self"]), a["dim"], start, start + a["split_sizes"][item])
    return Node(node.name, "aten.slice.Tensor", torch.ops.aten.slice.Tensor, args, node.out,
                scope=node.scope)  # fmt: skip


# --- splitting a Linear by its readers -------------------------------------------------


def split_linear(graph: Graph) -> Graph:
    """Each Linear whose output is read only through index ops, each reader
    taking every token of one block of output features, the blocks disjoint,
    as one Linear per block (:mod:`ipu_compiler.rewrite`)."""
    for node in list(graph.nodes):
        if node.op == LINEAR and graph.producer(node.out) is node:
            split = _split(graph, node)
            if split is not None:
                graph = split
    return graph


def _alias_tree(graph: Graph, root: str) -> list[Node] | None:
    """The index ops reachable from ``root`` through index ops, in graph
    order; ``None`` when a node that is no index op reads one of them (or
    ``root``), or ``root`` is a graph result."""
    if graph.is_result(root):
        return None  # the caller reads the whole output: nothing to split
    found: list[Node] = []
    frontier = [root]
    while frontier:
        value = frontier.pop()
        for user in graph.users(value):
            if user.op not in ALIAS_OPS or user.reads[1:]:
                if value == root:
                    return None  # the whole output is read: nothing to split
                continue
            found.append(user)
            frontier.append(user.out)
    order = {n.name: i for i, n in enumerate(graph.nodes)}
    return sorted({n.name: n for n in found}.values(), key=lambda n: order[n.name])


def _read(graph: Graph, tree: Sequence[Node]) -> list[Node]:
    """The index ops whose result something other than an index op reads."""
    return [
        n
        for n in tree
        if graph.is_result(n.out) or any(u.op not in ALIAS_OPS for u in graph.users(n.out))
    ]


def _strides(pos: np.ndarray) -> tuple[list[int], int] | None:
    """``(stride, offset)`` with ``pos[i] == offset + sum(i_d stride_d)``, if any."""
    offset = int(pos.flat[0]) if pos.size else 0
    stride = []
    for d, size in enumerate(pos.shape):
        step = [0] * pos.ndim
        step[d] = 1 if size > 1 else 0
        stride.append(int(pos[tuple(step)]) - offset if size > 1 else 0)
    grid = np.indices(pos.shape).reshape(pos.ndim, -1)
    want = offset + (np.asarray(stride)[:, None] * grid).sum(axis=0)
    return (stride, offset) if np.array_equal(want, pos.ravel()) else None


def _blocks(
    graph: Graph, node: Node
) -> tuple[list[Node], dict[str, np.ndarray], dict[str, tuple[int, int]]] | None:
    """The Linear's index ops, each one's indices into its output, and the
    feature block each read one takes (by its result); ``None`` when no
    split is worth it."""
    tree = _alias_tree(graph, node.out)
    if not tree:
        return None
    *lead, width = graph.values[node.out].shape
    ids = alias_ids(graph, tree, node.out)
    blocks: dict[str, tuple[int, int]] = {}
    for n in _read(graph, tree):
        flat = ids[n.out].ravel()
        features = np.unique(flat % width)
        first, stop = int(features[0]), int(features[-1]) + 1
        if stop - first != features.size or np.unique(flat).size != math.prod(lead) * features.size:
            return None  # not every token of one contiguous block
        blocks[n.out] = (first, stop)
    spans = sorted(set(blocks.values()))
    if len(spans) < 2 or any(b[0] < p[1] for p, b in zip(spans, spans[1:], strict=False)):
        return None  # one block, or blocks that overlap: nothing to gain
    return tree, ids, blocks


def _split(graph: Graph, node: Node) -> Graph | None:
    a = node.arguments()
    weight, bias = graph.values[a["weight"]], a["bias"]
    if weight.data is None or (bias is not None and graph.values[bias].data is None):
        return None
    found = _blocks(graph, node)
    if found is None:
        return None
    tree, ids, blocks = found
    *lead, width = graph.values[node.out].shape
    values = dict(graph.values)
    made: dict[tuple[int, int], str] = {}
    new: list[Node] = []
    act = _own_act(graph, node)
    for first, stop in sorted(set(blocks.values())):
        name = f"{node.out}.{first}_{stop}"
        w = _slice_param(values, weight, first, stop)
        b = None if bias is None else _slice_param(values, values[bias], first, stop)
        values[name] = Value(name, (*lead, stop - first), "node")
        x = node.args[0]
        if act is not None:  # each block its own copy: each Linear fuses it
            x = ref(f"{act.out}.{first}_{stop}")
            values[x] = replace(values[act.out], name=x)
            new.append(replace(act, name=x, out=x))
        args = (x, ref(w), None if b is None else ref(b))
        new.append(Node(name, LINEAR, node.target, args, name, scope=node.scope))
        made[(first, stop)] = name
    views = _block_views(graph, node, ids, blocks, made)
    if views is None:
        return None
    new += views[0]
    kept = views[1]
    gone = {n.name for n in tree} - kept | ({act.name} if act is not None else set())
    nodes: list[Node] = []
    for n in graph.nodes:
        if n.name == node.name:
            nodes += new
        elif n.name not in gone:
            nodes.append(n)
    return rebuild(graph, nodes, values)


def _block_views(
    graph: Graph,
    node: Node,
    ids: dict[str, np.ndarray],
    blocks: dict[str, tuple[int, int]],
    made: dict[tuple[int, int], str],
) -> tuple[list[Node], set[str]] | None:
    """Each read block (:func:`_blocks`) as a view of its own Linear (``made``), and
    the names of ``node``'s index ops that stay, after a view."""
    width = graph.values[node.out].shape[-1]
    views: dict[str, Node] = {}
    kept: set[str] = set()
    for value, block in blocks.items():
        found = _strided(graph, node.out, value, ids, (*block, width))
        if found is None:
            return None
        n, strided, after = found
        kept |= {m.name for m in after}
        args = (ref(made[block]), list(ids[n.out].shape), *strided)
        views[n.name] = Node(n.name, "aten.as_strided.default", torch.ops.aten.as_strided.default,
                             args, n.out, scope=n.scope)  # fmt: skip
    return list(views.values()), kept


def _strided(
    graph: Graph, root: str, read: str, ids: dict[str, np.ndarray], block: tuple[int, int, int]
) -> tuple[Node, tuple[list[int], int], list[Node]] | None:
    """The last index op on the way from ``root`` (a Linear's output) to ``read``
    whose result is one strided view of all of ``block`` (its first feature, the
    one past its last, and all the output's): the op, the view, the ops after it."""
    first, stop, width = block
    after: list[Node] = []
    value = read
    while value != root and ids[value].size == ids[read].size:
        node = graph.producer(value)
        assert node is not None  # an index op of the tree
        flat = ids[value]
        strided = _strides((flat // width) * (stop - first) + (flat % width - first))
        if strided is not None:
            return node, strided, after[::-1]
        after.append(node)
        value = str(node.args[0])
    return None


def _own_act(graph: Graph, node: Node) -> Node | None:
    """The activation only the Linear ``node`` reads, of the ones a pattern fuses
    into the Linear after it: split, each block computes it once more."""
    act = graph.producer(node.args[0])
    if act is None or ACT.get(act.op) not in INPUT_ACTS or len(graph.users(act.out)) != 1:
        return None
    return None if graph.is_result(act.out) else act


def _slice_param(values: dict[str, Value], param: Value, first: int, stop: int) -> str:
    assert param.data is not None
    name = f"{param.name}.{first}_{stop}"
    target = f"{param.target}[{first}:{stop}]" if param.target else ""
    values[name] = Value(name, (stop - first, *param.shape[1:]), param.kind,
                         np.ascontiguousarray(param.data[first:stop]), target)  # fmt: skip
    return name
