"""Legalisation's rules for attention and masks: finite scores,
``scaled_dot_product_attention`` as the IPU's three ops, and each mask or
table the host makes for several layers made once
(:mod:`ipu_compiler.rewrite` has the order and describes each).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import Any

import numpy as np
import torch

import ipu_compiler.ops  # noqa: F401 -- registers torch.ops.ipu.*
from ipu_compiler import storage
from ipu_compiler.capture import Graph, Node, Value, ref
from ipu_compiler.host import random
from ipu_compiler.ops import MASKED
from ipu_compiler.patterns.core import sole
from ipu_compiler.rewrite_common import ADD, MUL, SDPA, alias_ids, host_made, rebuild
from ipu_compiler.storage import ALIAS_OPS

__all__ = [
    "finite_masks",
    "expand_attention",
    "shared_preparation",
]


def finite_masks(graph: Graph) -> Graph:
    """No score a mask hides below :data:`~ipu_compiler.ops.MASKED`: a kernel's
    input holds no ``-inf``, and the lowest FP32 number overflows once scaled.

    A constant a ``where`` or an add puts in a softmax's input is limited as it
    is compiled; a mask of numbers given at run time (an attention's, or one
    added to a softmax's input) by a clamp on the host, where it enters. (A row
    masked whole is then even weights, where torch gives NaN.)"""
    masks = _Masks(graph)
    for node in graph.nodes:
        if node.op == SDPA:
            mask = node.arguments()["attn_mask"]
            if mask is not None and graph.values[mask].data is None:
                node = masks.reading(node, mask)
        elif node.op in _MASKING and _is_masking(graph, node):
            for value in node.reads:
                if graph.values[value].data is not None or _is_mask(graph, node, value):
                    node = masks.reading(node, value)
        masks.nodes.append(node)
    return rebuild(graph, masks.nodes, masks.values).pruned()


_SOFTMAX = frozenset({"aten.softmax.int", "aten._softmax.default"})
_MASKING = frozenset({"aten.where.self", ADD})


def _is_masking(graph: Graph, node: Node) -> bool:
    """Whether only a softmax reads ``node``."""
    reader = sole(graph, node.out)
    return reader is not None and reader.op in _SOFTMAX and reader.args[0] == node.out


def _is_mask(graph: Graph, add: Node, value: str) -> bool:
    """Whether ``value`` is a run-time mask ``add`` adds to attention scores."""
    others = [v for v in add.reads if v != value]
    return add.op == ADD and any(_are_scores(graph, v) for v in others)


def _are_scores(graph: Graph, value: str) -> bool:
    """Whether ``value`` is a product of two run-time matrices, or ops on it
    and constants only (a scale, a view)."""
    node = graph.producer(value)
    while node is not None and node.op != "aten.bmm.default":
        given = [v for v in node.reads if graph.values[v].data is None]
        node = graph.producer(given[0]) if len(given) == 1 else None
    return node is not None


class _Masks:
    """The finite copy of each mask, made once however many layers read it, and
    the nodes so far."""

    def __init__(self, graph: Graph) -> None:
        self.graph, self.values = graph, dict(graph.values)
        self.nodes: list[Node] = []
        self.made: dict[str, str] = {}

    def reading(self, node: Node, mask: str) -> Node:
        """``node`` with the finite copy of ``mask`` in its place."""
        if mask not in self.made:
            self.made[mask] = self._finite(mask)
        new = self.made[mask]
        return node if new == mask else node.reading({mask: new})

    def _finite(self, mask: str) -> str:
        value, node = self.values[mask], self.graph.producer(mask)
        if not value.floating:
            return mask
        name = f"{mask}.finite"
        if value.data is not None:
            if not (value.data < MASKED).any():
                return mask
            self.values[name] = replace(
                value, name=name, data=np.asarray(np.maximum(value.data, MASKED))
            )
            return name
        if node is None or host_made(self.graph, mask):
            clamp, args = torch.ops.aten.clamp.default, (ref(mask), MASKED)
            made = Node(name, str(clamp), clamp, args, name)
        elif node.op in ALIAS_OPS or node.op == ADD:
            made = node
            for v in node.reads:
                made = self.reading(made, v)
        elif node.op == MUL:  # (1 - kept) * lowest
            made = self._limited(node)
        else:
            return mask  # a kernel's result: finite
        if made is node:
            return mask
        self.values[name] = replace(value, name=name, kind="node")
        self.nodes.append(replace(made, name=name, out=name))
        return name

    def _limited(self, product: Node) -> Node:
        """``product`` with a constant factor below ``MASKED`` limited."""
        for v in product.reads:
            if self.values[v].data is not None:
                product = self.reading(product, v)
        args = tuple(max(a, MASKED) if isinstance(a, float) else a for a in product.args)
        return product if args == product.args else replace(product, args=args)


def shared_preparation(graph: Graph) -> Graph:
    """Each value the host makes, made once: a layer that prepares the same mask
    or the same positions' rotary rows as an earlier one reads the earlier one's.
    (An op a kernel computes is left alone: another reader could keep a pattern
    from fusing it.)"""
    known: dict[str, str] = {}  # a value -> the first one equal to it
    first: dict[Any, str] = {}  # what a value is computed from -> it
    shared: dict[str, str] = {}
    for node in graph.nodes:
        if random(node):
            continue
        alike = node.reading(known)
        key = (node.op, repr(alike.args), repr(sorted(alike.kwargs.items())), node.item)
        same = first.setdefault(key, node.out)
        if same != node.out:
            known[node.out] = same
            if host_made(graph, node.out) and not graph.is_result(node.out):
                shared[node.out] = same
    if not shared:
        return graph
    return replace(graph, nodes=[n.reading(shared) for n in graph.nodes]).pruned()


# --- attention -------------------------------------------------------------------------


def expand_attention(graph: Graph) -> Graph:
    """Each ``scaled_dot_product_attention`` without dropout as
    ``attn_v(attn_softmax(attn_scores(q, k, causal, bias), scale), v)``, an
    explicit mask the scores' ``bias`` where every head's and batch's is one, a
    sum of its own where not (a position bias a head: T5, Swin);
    the result keeps the attention's name, so its readers are unchanged."""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        if node.op != SDPA:
            nodes.append(node)
            continue
        a = node.arguments()
        q, k, v, out = a["query"], a["key"], a["value"], node.out
        k, v = _unrepeated(graph, q, k, v, values, nodes)
        taken = _expandable(values[q].shape, values[k].shape, values[v].shape, a["scale"])
        *lead, lq, d = values[q].shape
        lk = values[k].shape[-2]
        scale = a["scale"] if a["scale"] is not None else 1.0 / math.sqrt(d)
        if not taken or a["dropout_p"] != 0:
            nodes.append(node)
            continue
        bias, reads_any, shared = None, None, True
        if a["attn_mask"] is not None:
            bias, reads_any, shared = _score_bias(node, values, nodes, (*lead, lq, lk), scale)
        s, e, rv = f"{out}.scores", f"{out}.exp", f"{out}.rsum"
        values[s] = Value(s, (*lead, lq, lk), "node")
        values[e] = Value(e, (*lead, lq, lk), "node")
        values[rv] = Value(rv, (*lead, lq), "node")
        at: dict[str, Any] = {"scope": node.scope}
        softmax = torch.ops.ipu.attn_softmax.default
        inside = ref(bias) if bias is not None and shared else None
        nodes.append(Node(s, "ipu.attn_scores.default", torch.ops.ipu.attn_scores.default,
                          (ref(q), ref(k), bool(a["is_causal"]), inside), s, **at))  # fmt: skip
        if bias is not None and not shared:  # each head's own: a step between
            values[f"{s}.biased"] = replace(values[s], name=f"{s}.biased")
            nodes.append(Node(f"{s}.biased", "aten.add.Tensor", torch.ops.aten.add.Tensor,
                              (ref(s), ref(bias)), f"{s}.biased", **at))  # fmt: skip
            s = f"{s}.biased"
        nodes += [
            Node(e, "ipu.attn_softmax.default", softmax, (ref(s), float(scale)), e, **at, item=0),
            Node(rv, "ipu.attn_softmax.default", softmax, (ref(s), float(scale)), rv, **at, item=1),
        ]  # fmt: skip
        if reads_any is not None:  # a query that may read no key: torch gives 0
            values[f"{rv}.kept"] = replace(values[rv], name=f"{rv}.kept")
            nodes.append(Node(f"{rv}.kept", MUL, torch.ops.aten.mul.Tensor,
                              (ref(rv), ref(reads_any)), f"{rv}.kept", **at))  # fmt: skip
            rv = f"{rv}.kept"
        nodes.append(Node(out, "ipu.attn_v.default", torch.ops.ipu.attn_v.default,
                          (ref(e), ref(rv), ref(v)), out, **at))  # fmt: skip
    return rebuild(graph, nodes, values).pruned()


def _score_bias(
    node: Node, values: dict[str, Value], nodes: list[Node], shape: tuple[int, ...], scale: float
) -> tuple[str | None, str | None, bool]:
    """``node``'s mask as what the unscaled scores (``shape``, ``[.., Lq, Lk]``)
    add; 1 for each query that may read a key, 0 for one that may not (``None``:
    all may); and whether every head and batch has the same: then both are one
    head's, ``[Lq, Lk]`` and ``[Lq]``. Constants, or computed by ops added to
    ``nodes`` (a bool mask's on the host: no kernel holds one)."""
    mask = values[node.arguments()["attn_mask"]]
    bias, some = f"{node.out}.bias", f"{node.out}.reads_any"
    size, aten = shape[-2:], torch.ops.aten
    if mask.data is not None:
        kept = mask.data if mask.data.dtype == bool else ~np.isneginf(mask.data)
        added = np.where(mask.data, 0.0, MASKED) if mask.data.dtype == bool else mask.data / scale
        full = np.broadcast_to(np.maximum(added, MASKED), shape)
        reads = np.broadcast_to(kept, shape).any(axis=-1).astype(np.float64)
        first, once = full.reshape(-1, *size)[0], reads.reshape(-1, size[0])[0]
        shared = bool((full == first).all() and (reads == once).all())
        if shared:
            full, reads = first, once
        values[bias] = Value(bias, full.shape, "const", np.ascontiguousarray(full))
        if reads.all():
            return bias, None, shared
        values[some] = Value(some, reads.shape, "const", np.ascontiguousarray(reads))
        return bias, some, shared
    shared = mask.shape[-2:] == size and math.prod(mask.shape) == math.prod(size)

    def add(name: str, target: Any, args: tuple[Any, ...], of: tuple[int, ...], **more: Any) -> str:
        values[name] = replace(mask, name=name, shape=of, kind="node", **more)
        nodes.append(Node(name, str(target), target, args, name, scope=node.scope))
        return name

    given = mask.name
    if shared and mask.shape != size:
        given = add(f"{bias}.one", aten.view.default, (ref(given), list(size)), size)
    elif not shared and mask.shape != shape:
        given = add(f"{bias}.all", aten.expand.default, (ref(given), list(shape)), shape)
    of = values[given].shape
    if mask.floating:  # a kernel's input: finite, so every key is read
        return add(bias, aten.mul.Tensor, (ref(given), 1 / scale), of), None, shared
    number = {"dtype": Value("", (), "node").dtype}
    add(bias, aten.where.Scalar, (ref(given), 0.0, MASKED), of, **number)
    held = add(f"{some}.bool", aten.any.dim, (ref(given), len(of) - 1), of[:-1])
    add(some, aten.where.Scalar, (ref(held), 1.0, 0.0), of[:-1], **number)
    return bias, some, shared


def _unrepeated(
    graph: Graph, q: str, k: str, v: str, values: dict[str, Value], nodes: list[Node]
) -> tuple[str, str]:
    """K and V before the model repeated their heads for Q's (views of them,
    added to ``nodes``, where their axes are not Q's); both as given unless
    each has a head for as many of Q's, the same number in every batch."""
    found = [s for t in (k, v) if (s := _heads_source(graph, t)) is not None]
    lead = values[q].shape[:-3]
    if len(found) < 2 or len({math.prod(values[s].shape[:-2]) for s in found}) != 1:
        return k, v
    if math.prod(values[found[0]].shape[:-2]) % math.prod(lead):
        return k, v  # heads that several batches share
    out = []
    for name, source in zip((k, v), found, strict=True):
        *held, n, d = values[source].shape
        shape = (*lead, math.prod(held) // math.prod(lead), n, d)
        if values[source].shape != shape:
            made = f"{name}.once"
            if made not in values:
                values[made] = Value(made, shape, "node", dtype=values[source].dtype)
                nodes.append(Node(made, "aten.view.default", torch.ops.aten.view.default,
                                  (ref(source), list(shape)), made))  # fmt: skip
            source = made
        out.append(source)
    return out[0], out[1]


def _heads_source(graph: Graph, value: str) -> str | None:
    """The value each of whose heads (``[.., L, D]``) ``value`` holds the same
    number of times in a row, through index ops only."""
    *_, n, d = graph.values[value].shape
    size = graph.values[value].numel
    for source, path in itertools.islice(storage.sources(graph, value), 1, None):
        shape = graph.values[source].shape
        if shape[-2:] != (n, d) or not 0 < math.prod(shape) < size or size % math.prod(shape):
            continue
        got = alias_ids(graph, path, source)[value].reshape(-1, n, d)
        once = np.arange(math.prod(shape)).reshape(-1, n, d)
        if np.array_equal(got, once.repeat(size // math.prod(shape), axis=0)):
            return source
    return None


def _expandable(
    q: tuple[int, ...], k: tuple[int, ...], v: tuple[int, ...], scale: float | None
) -> bool:
    """Whether the three ops compute this attention: a head axis, one batch
    shape, K and V heads that each serve as many of Q's, and a scale > 0 (the
    exponent is at most 0 only then)."""
    if min(len(q), len(k), len(v)) < 3 or not q[:-3] == k[:-3] == v[:-3]:
        return False
    return k[-3] == v[-3] and q[-3] % k[-3] == 0 and (scale is None or scale > 0)
