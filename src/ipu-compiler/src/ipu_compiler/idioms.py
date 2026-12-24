"""Ops a model spells out, recognised and put back as the one op they are:
among the first of legalisation's rules (:mod:`ipu_compiler.rewrite`), which then
rewrites that op as it does the op itself.

* :func:`fuse_attention`: ``softmax(q k^T scale + biases) v`` in matrix
  products ("eager" attention: BERT, T5, Swin, GPT-2) is
  ``scaled_dot_product_attention``;
* :func:`fuse_l2_norm`: ``x / max(||x||, eps)`` (``normalize``) is an RMSNorm
  (:mod:`ipu_compiler.patterns.norm`) weighted by ``1 / sqrt(F)``;
* :func:`fuse_layer_norm`: ``(x - mean) / sqrt(mean((x - mean)^2) + eps)`` over
  one axis (ConvNeXt's and SAM's ``LayerNorm2d``) is ``layer_norm``;
* :func:`fuse_gelu`: ``x / 2 (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`` is
  ``gelu(x, approximate="tanh")``.

An idiom is matched whole or left alone: every op between is read by the next
one only, and every constant is held to its value.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from ipu_compiler.capture import Graph, Node, Value, ref
from ipu_compiler.patterns.core import number, op_overload, sole
from ipu_compiler.storage import ALIAS_OPS

__all__ = ["fuse_attention", "fuse_gelu", "fuse_l2_norm", "fuse_layer_norm"]

#: A masked score at most this has weight 0: ``exp`` underflows, in float64
#: too, for any score in range beside it.
MASKED = -1e9
#: A finite score in place of ``-inf``.
FINITE = -1e30


def fuse_attention(graph: Graph) -> Graph:
    """Each ``bmm(softmax(bmm(q, kt) scale + biases), v)`` as
    ``scaled_dot_product_attention(q, kt^T, v)``, its mask the biases' sum (a
    position bias, a ``-inf`` where a key is hidden)."""
    return _replaced(graph, "aten.bmm.default", _attention)


def fuse_gelu(graph: Graph) -> Graph:
    """Each product that is the tanh approximation of GELU as ``gelu``."""
    return _replaced(graph, "aten.mul.Tensor", _gelu)


def fuse_l2_norm(graph: Graph) -> Graph:
    """Each ``x / max(||x||_2, eps)`` over the last axis as the ops of an RMSNorm:
    ``x rsqrt(mean(x^2) + eps^2 / F) / sqrt(F)``. (``sqrt(||x||^2 + eps^2)`` for the
    larger of the two: apart only where ``||x||`` is about ``eps``.)"""
    return _replaced(graph, "aten.div.Tensor", _l2_norm)


def fuse_layer_norm(graph: Graph) -> Graph:
    """Each ``(x - mean(x)) / sqrt(mean((x - mean(x))^2) + eps)``, the means over
    one axis, as ``layer_norm`` with that axis last."""
    return _replaced(graph, "aten.div.Tensor", _layer_norm)


Rule = Callable[[Graph, Node, dict[str, Value]], "list[Node] | None"]


def _replaced(graph: Graph, op: str, rule: Rule) -> Graph:
    """``graph``, each ``op`` node ``rule`` recognises replaced by its nodes,
    and the ones only it read dropped."""
    values = dict(graph.values)
    nodes: list[Node] = []
    found = False
    for node in graph.nodes:
        made = rule(graph, node, values) if node.op == op else None
        found = found or made is not None
        nodes += [node] if made is None else made
    return replace(graph, values=values, nodes=nodes).pruned() if found else graph


# --- what an operand is ------------------------------------------------------------------


def _made_by(graph: Graph, value: object, *ops: str) -> Node | None:
    """The node of one of ``ops`` that makes ``value``, read by one node only."""
    if not isinstance(value, str):
        return None
    node = graph.producer(value)
    return node if node is not None and node.op in ops and sole(graph, value) else None


def _relabelled(graph: Graph, value: str) -> str:
    """The value ``value`` is, its axes only grouped otherwise (views, and
    expands to the shape it has), each read by the next only."""
    while True:
        node = _made_by(graph, value, *ALIAS_OPS)
        if node is None or not _keeps_order(graph, node):
            return value
        value = node.args[0]


def _keeps_order(graph: Graph, node: Node) -> bool:
    before, after = graph.values[node.args[0]].shape, graph.values[node.out].shape
    if math.prod(before) != math.prod(after):
        return False
    ids = torch.arange(math.prod(before)).reshape(before)
    return torch.equal(node.target(ids, *node.args[1:], **node.kwargs).reshape(-1), ids.reshape(-1))


def _with_number(graph: Graph, node: Node | None) -> tuple[str, float] | None:
    """``(x, c)`` when ``node`` is ``x`` and a number ``c``, in either order
    (an add's ``alpha`` 1)."""
    if node is None or node.arguments().get("alpha", 1) != 1:
        return None
    a, b = node.args[:2]
    for x, c in ((a, number(graph, b)), (b, number(graph, a))):
        if c is not None and isinstance(x, str):
            return x, c
    return None


# --- LayerNorm ---------------------------------------------------------------------------


def _layer_norm(graph: Graph, node: Node, values: dict[str, Value]) -> list[Node] | None:
    over, by = node.args
    centred = _centred(graph, over)
    root = _made_by(graph, by, "aten.sqrt.default")
    total = _with_number(graph, _made_by(graph, root.args[0], "aten.add.Tensor")) if root else None
    variance = _made_by(graph, total[0], "aten.mean.dim") if total else None
    square = _made_by(graph, variance.args[0], "aten.pow.Tensor_Scalar") if variance else None
    if centred is None or total is None or variance is None or square is None:
        return None
    x, axis = centred
    if square.args[1] != 2 or _centred(graph, square.args[0]) != centred:
        return None
    if _mean_axis(graph, variance) != axis:
        return None
    shape = graph.values[x].shape
    order = [a for a in range(len(shape)) if a != axis] + [axis]
    back = [order.index(a) for a in range(len(shape))]
    last = tuple(shape[a] for a in order)
    aten, out = torch.ops.aten, node.out
    for name in (f"{out}.last", f"{out}.normed"):
        values[name] = replace(values[out], name=name, shape=last)
    return [
        Node(f"{out}.last", "aten.permute.default", aten.permute.default, (ref(x), order),
             f"{out}.last", scope=node.scope),
        Node(f"{out}.normed", "aten.layer_norm.default", aten.layer_norm.default,
             (ref(f"{out}.last"), [shape[axis]], None, None, total[1]), f"{out}.normed",
             scope=node.scope),
        Node(node.name, "aten.permute.default", aten.permute.default,
             (ref(f"{out}.normed"), back), out, scope=node.scope),
    ]  # fmt: skip


def _mean_axis(graph: Graph, mean: Node) -> int | None:
    """The one axis ``mean`` is over, kept."""
    a = mean.arguments()
    axes = a["dim"] or []
    if len(axes) != 1 or not a["keepdim"]:
        return None
    return int(axes[0]) % len(graph.values[a["self"]].shape)


def _centred(graph: Graph, value: object) -> tuple[str, int] | None:
    """``(x, axis)`` when ``value`` is ``x`` less its mean over ``axis``."""
    node = graph.producer(value) if isinstance(value, str) else None
    if node is None or node.op != "aten.add.Tensor" or node.arguments()["alpha"] != -1:
        return None
    x, mean = node.args[:2]
    of = graph.producer(mean) if isinstance(mean, str) else None
    if of is None or of.op != "aten.mean.dim" or of.args[0] != x:
        return None
    axis = _mean_axis(graph, of)
    return None if axis is None else (str(x), axis)


# --- attention ---------------------------------------------------------------------------


def _attention(graph: Graph, node: Node, values: dict[str, Value]) -> list[Node] | None:
    weights, v = node.args
    softmax = _made_by(
        graph, _relabelled(graph, weights), "aten._softmax.default", "aten.softmax.int"
    )
    if softmax is None:
        return None
    scores, dim = softmax.args[:2]
    if dim not in (-1, len(graph.values[scores].shape) - 1):
        return None
    found = _scores(graph, scores)
    if found is None:
        return None
    q, kt = found.product.args
    n, d, lk = graph.values[kt].shape
    lq = graph.values[q].shape[1]
    if graph.values[softmax.out].shape[-2:] != (lq, lk) or found.scale <= 0:
        return None  # normalised over another axis than the keys; exp(-s) has no bound
    k = f"{node.out}.key"
    values[k] = Value(k, (n, lk, d), "node")
    aten = torch.ops.aten
    mask, causal, made = _mask(graph, node, found.biases, (n, lq, lk), values)
    return [
        *made,
        Node(k, "aten.transpose.int", aten.transpose.int, (ref(kt), 1, 2), k, scope=node.scope),
        Node(node.name, "aten.scaled_dot_product_attention.default",
             aten.scaled_dot_product_attention.default,
             (ref(q), ref(k), ref(v), None if mask is None else ref(mask), 0.0, causal),
             node.out, {"scale": found.scale}, node.scope),
    ]  # fmt: skip


@dataclass(frozen=True)
class _Scores:
    """``product scale + biases``: each bias a value (one that broadcasts to the
    shape with it), or a condition's value and what it adds where it is false."""

    product: Node
    scale: float = 1.0
    biases: tuple[_Bias, ...] = ()


@dataclass(frozen=True)
class _Bias:
    value: str
    shape: tuple[int, ...]  # the scores', where it is added
    hidden: float | None = None  # a condition's: added where it is ``hides``
    hides: bool = False


def _scores(graph: Graph, value: object) -> _Scores | None:
    """What an attention's softmax reads, or ``None`` for something else."""
    if not isinstance(value, str) or value not in graph.values:
        return None
    value = _relabelled(graph, value)
    shape = graph.values[value].shape
    node = _made_by(
        graph, value, "aten.bmm.default", "aten.mul.Tensor", "aten.add.Tensor", "aten.where.self"
    )
    if node is None or node.op == "aten.bmm.default":
        return None if node is None else _Scores(node)
    if node.op == "aten.mul.Tensor":
        scaled = _with_number(graph, node)
        inner = _scores(graph, scaled[0]) if scaled is not None else None
        if scaled is None or inner is None or inner.biases:
            return None
        return replace(inner, scale=inner.scale * scaled[1])
    if node.op == "aten.where.self":
        condition, a, b = node.args
        ways = [(a, b, False), (b, a, True)]  # masked_fill: the number where it holds
        given = [(s, _Bias(condition, shape, number(graph, c), hides)) for s, c, hides in ways]
    else:
        a, b = node.args[:2]
        given = [(s, _Bias(c, shape)) for s, c in ((a, b), (b, a)) if isinstance(c, str)]
        if node.arguments()["alpha"] != 1:
            return None
    for s, bias in given:
        low = bias.hidden
        if node.op == "aten.where.self" and (low is None or low > MASKED):
            continue
        inner = _scores(graph, s)
        if inner is not None and graph.values[s].shape == shape:
            return replace(inner, biases=(*inner.biases, bias))
    return None


def _mask(
    graph: Graph,
    node: Node,
    biases: tuple[_Bias, ...],
    shape: tuple[int, int, int],
    values: dict[str, Value],
) -> tuple[str | None, bool, list[Node]]:
    """``biases`` as the attention's ``attn_mask`` (``None``: they are 0), whether
    they are the causal mask instead, and the nodes that sum the computed ones."""
    fixed = np.zeros(shape)
    nodes: list[Node] = []
    terms: list[str] = []

    def add(op: str, args: tuple[Any, ...], of: tuple[int, ...]) -> str:
        name = f"{node.out}.mask{len(nodes)}"
        values[name] = Value(name, of, "node")
        nodes.append(Node(name, op, op_overload(op), args, name, scope=node.scope))
        return name

    for bias in biases:
        held = graph.values[bias.value]
        if held.data is not None:
            data = held.data
            if bias.hidden is not None:
                data = np.where((data != 0) == bias.hides, bias.hidden, 0.0)
            fixed = fixed + np.broadcast_to(data, bias.shape).reshape(shape)
        else:
            terms.append(_computed(graph, bias, shape, add))
    if fixed.any():
        causal = np.tril(np.ones(shape[1:], dtype=bool))
        hidden = fixed <= MASKED
        if not terms and (hidden | (fixed == 0)).all() and (hidden == ~causal).all():
            return None, True, nodes
        name = f"{node.out}.mask"
        values[name] = Value(name, shape, "const", fixed)
        terms.append(name)
    while len(terms) > 1:
        a, b = terms.pop(), terms.pop()
        terms.append(add("aten.add.Tensor", (ref(a), ref(b)), shape))
    return (terms[0] if terms else None), False, nodes


def _computed(graph: Graph, bias: _Bias, shape: tuple[int, ...], add: Callable[..., str]) -> str:
    """The value a computed ``bias`` adds to scores of ``shape``, by nodes ``add`` makes."""
    term, of = bias.value, graph.values[bias.value].shape
    if bias.hidden is not None:
        low = max(bias.hidden, FINITE)
        shown = (low, 0.0) if bias.hides else (0.0, low)
        term = add("aten.where.Scalar", (ref(term), *shown), of)
    if of != bias.shape:
        term = add("aten.expand.default", (ref(term), list(bias.shape)), bias.shape)
    if bias.shape != shape:
        term = add("aten.view.default", (ref(term), list(shape)), shape)
    return term


# --- GELU --------------------------------------------------------------------------------


def _gelu(graph: Graph, node: Node, values: dict[str, Value]) -> list[Node] | None:
    for half, gate in (node.args, node.args[::-1]):
        x = _scaled_by(graph, half, 0.5)
        if x is not None and _tanh_gate(graph, gate, x):
            gelu = torch.ops.aten.gelu.default
            return [Node(node.name, "aten.gelu.default", gelu, (ref(x),), node.out,
                         {"approximate": "tanh"}, node.scope)]  # fmt: skip
    return None


def _scaled_by(graph: Graph, value: object, by: float) -> str | None:
    """``x`` when ``value`` is ``x by``."""
    found = _with_number(graph, _made_by(graph, value, "aten.mul.Tensor"))
    return found[0] if found is not None and math.isclose(found[1], by, rel_tol=1e-6) else None


def _tanh_gate(graph: Graph, value: object, x: str) -> bool:
    """``value`` is ``1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))``."""
    one = _with_number(graph, _made_by(graph, value, "aten.add.Tensor"))
    if one is None or one[1] != 1:
        return False
    tanh = _made_by(graph, one[0], "aten.tanh.default")
    inner = None if tanh is None else _scaled_by(graph, tanh.args[0], math.sqrt(2 / math.pi))
    total = _made_by(graph, inner, "aten.add.Tensor")
    if total is None or total.arguments()["alpha"] != 1 or x not in total.args[:2]:
        return False
    cubed = total.args[1] if total.args[0] == x else total.args[0]
    cube = _made_by(graph, _scaled_by(graph, cubed, 0.044715), "aten.pow.Tensor_Scalar")
    return cube is not None and tuple(cube.args) == (x, 3)


# --- the L2 norm -------------------------------------------------------------------------

#: The largest ``eps`` taken: the two norms agree past 1e3 times it.
_L2_EPS = 1e-6


def _normed(graph: Graph, value: str) -> str | None:
    """``x`` when ``value`` is ``||x||_2`` over the last axis, kept: one op, or
    ``(sum(x^2))^0.5`` (what torch 2.14 decomposes that op into)."""
    norm = _made_by(graph, value, "aten.linalg_vector_norm.default")
    if norm is None:
        root = _made_by(graph, value, "aten.pow.Tensor_Scalar", "aten.sqrt.default")
        if root is None or root.args[1:] not in ((), (0.5,)):
            return None
        norm = _made_by(graph, root.args[0], "aten.sum.dim_IntList")
        square = _made_by(graph, norm.args[0], "aten.pow.Tensor_Scalar") if norm else None
        if norm is None or square is None or square.args[1] != 2:
            return None
        x = square.args[0]
    else:
        x = norm.args[0]
        if norm.arguments()["ord"] != 2:
            return None
    a = norm.arguments()
    rank = len(graph.values[x].shape)
    last = a["dim"] is not None and [d % rank for d in a["dim"]] == [rank - 1]
    return x if last and a["keepdim"] and a["dtype"] is None else None


def _l2_norm(graph: Graph, node: Node, values: dict[str, Value]) -> list[Node] | None:
    x, by = node.args
    if not isinstance(x, str) or not isinstance(by, str):
        return None
    shape = graph.values[x].shape
    held = _made_by(graph, by, "aten.expand.default")
    by = by if held is None else held.args[0]
    clamp, eps = _made_by(graph, by, "aten.clamp.default"), 0.0
    if clamp is not None:
        a = clamp.arguments()
        low = number(graph, a["min"])
        if low is None or a["max"] is not None or not 0 <= low <= _L2_EPS:
            return None
        by, eps = clamp.args[0], low
    if _normed(graph, by) != x or graph.values[node.out].shape != shape:
        return None
    f, aten = shape[-1], torch.ops.aten
    out, one = node.out, (*shape[:-1], 1)
    weight = f"{out}.weight"
    values[weight] = Value(weight, (f,), "const", np.full(f, 1 / math.sqrt(f)))
    steps: list[tuple[str, Any, tuple[Any, ...], tuple[int, ...]]] = [
        ("squares", aten.pow.Tensor_Scalar, (ref(x), 2), shape),
        ("mean", aten.mean.dim, (ref(f"{out}.squares"), [-1], True), one),
        ("sum", aten.add.Tensor, (ref(f"{out}.mean"), eps * eps / f), one),
        ("inverse", aten.rsqrt.default, (ref(f"{out}.sum"),), one),
        ("scaled", aten.mul.Tensor, (ref(x), ref(f"{out}.inverse")), shape),
    ]
    made = []
    for name, target, args, size in steps:
        value = f"{out}.{name}"
        values[value] = Value(value, size, "node")
        made.append(Node(value, str(target), target, args, value, scope=node.scope))
    args = (ref(f"{out}.scaled"), ref(weight))
    made.append(Node(node.name, "aten.mul.Tensor", aten.mul.Tensor, args, out, scope=node.scope))
    return made
