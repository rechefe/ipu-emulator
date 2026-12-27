"""Legalisation's rules for convolutions and what stands around them: pooling,
upsampling, padding, groups, dilation, BatchNorm and patches
(:mod:`ipu_compiler.rewrite` has the order and describes each).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from ipu_compiler.capture import Graph, Node, Value, ref
from ipu_compiler.patterns.conv2d import BATCH_NORM, CONVOLUTION, batch_norm_terms
from ipu_compiler.patterns.core import sole
from ipu_compiler.rewrite_common import (
    AVG_POOL,
    CONV,
    LINEAR,
    MUL,
    NEAREST,
    rebuild,
    with_arguments,
)

__all__ = [
    "upsample_to_views",
    "pool_to_convolution",
    "dense_groups",
    "dense_dilation",
    "pad_with_zeros",
    "norm_to_affine",
    "patchify_conv",
]

_PAD = "aten.constant_pad_nd.default"


#: The widest window of a convolution kernel.
_WINDOW = 7


def upsample_to_views(graph: Graph) -> Graph:
    """Each nearest upsampling by whole numbers as a view with an axis of 1 after
    the rows and after the columns, those expanded, and a view back."""
    nodes: list[Node] = []
    values = dict(graph.values)
    aten = torch.ops.aten
    for node in graph.nodes:
        if node.op != NEAREST:
            nodes.append(node)
            continue
        x = str(node.args[0])
        n, c, h, w = values[x].shape
        *_, h_out, w_out = values[node.out].shape
        by = node.arguments()["scale_factors"]
        if h_out % h or w_out % w or (by is not None and (h * by[0], w * by[1]) != (h_out, w_out)):
            nodes.append(node)
            continue
        apart, each = (n, c, h, 1, w, 1), (n, c, h, h_out // h, w, w_out // w)
        names = [f"{node.out}.apart", f"{node.out}.each"]
        for name, shape in zip(names, (apart, each), strict=True):
            values[name] = replace(values[node.out], name=name, shape=shape)
        at: dict[str, Any] = {"scope": node.scope}
        nodes += [
            Node(names[0], "aten.view.default", aten.view.default, (ref(x), list(apart)),
                 names[0], **at),
            Node(names[1], "aten.expand.default", aten.expand.default,
                 (ref(names[0]), list(each)), names[1], **at),
            Node(node.name, "aten.reshape.default", aten.reshape.default,
                 (ref(names[1]), [n, c, h_out, w_out]), node.out, **at),
        ]  # fmt: skip
    return rebuild(graph, nodes, values)


def pool_to_convolution(graph: Graph) -> Graph:
    """Each average pooling over windows of one size (no padding, or padding
    counted) as a depthwise convolution; over the whole map, as its mean."""
    nodes: list[Node] = []
    values = dict(graph.values)
    aten = torch.ops.aten
    for node in graph.nodes:
        if node.op != AVG_POOL:
            nodes.append(node)
            continue
        a = node.arguments()
        x = str(a["self"])
        _, c, *size = values[x].shape if len(values[x].shape) == 4 else (0, 0)
        k, stride, pad = (_pair(a[n]) for n in ("kernel_size", "stride", "padding"))
        whole = a["divisor_override"] is None and not a["ceil_mode"] and len(size) == 2
        at: dict[str, Any] = {"scope": node.scope}
        if whole and k == size and not any(pad):
            args: tuple[Any, ...] = (ref(x), [2, 3], True)
            nodes.append(Node(node.name, "aten.mean.dim", aten.mean.dim, args, node.out, **at))
        elif whole and (not any(pad) or a["count_include_pad"]):
            weight = f"{node.out}.weight"
            values[weight] = Value(
                weight, (c, 1, *k), "const", np.full((c, 1, *k), 1 / math.prod(k))
            )
            args = (ref(x), ref(weight), None, stride or k, pad, [1, 1], False, [0, 0], c)
            nodes.append(Node(node.name, CONV, aten.convolution.default, args, node.out, **at))
        else:
            nodes.append(node)
    return rebuild(graph, nodes, values)


def dense_groups(graph: Graph) -> Graph:
    """Each convolution in groups, neither dense nor one filter a channel, as a
    dense one: a filter's weights over the other groups' channels are 0. (A dense
    kernel computes 128 output channels a word whatever the weights, so up to 128
    of them cost no more than a convolution a group.)"""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        a = node.arguments() if node.op == CONV else {}
        weight = values[a["weight"]] if a else None
        groups = a.get("groups", 1)
        if weight is None or weight.data is None or groups == 1 or a["transposed"]:
            nodes.append(node)
            continue
        cout, own, *kernel = weight.shape
        if own == 1 and cout == groups:
            nodes.append(node)
            continue
        dense = np.zeros((cout, own * groups, *kernel), dtype=weight.data.dtype)
        for g, filters in enumerate(np.split(weight.data, groups)):
            at = g * (cout // groups)
            dense[at : at + cout // groups, g * own : (g + 1) * own] = filters
        name = f"{node.out}.dense"
        values[name] = replace(weight, name=name, shape=dense.shape, data=dense)
        nodes.append(
            replace(node, args=with_arguments(node, weight=ref(name), groups=1), kwargs={})
        )
    return rebuild(graph, nodes, values)


def dense_dilation(graph: Graph) -> Graph:
    """Each dilated convolution as one without: zeros between its taps, while
    its window is at most :data:`_WINDOW` (the kernels')."""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        a = node.arguments() if node.op == CONV else {}
        weight = values[a["weight"]] if a else None
        apart = list(a.get("dilation", ()))
        if weight is None or weight.data is None or all(d == 1 for d in apart):
            nodes.append(node)
            continue
        size = [d * (k - 1) + 1 for d, k in zip(apart, weight.shape[2:], strict=True)]
        if max(size) > _WINDOW or a["transposed"]:
            nodes.append(node)
            continue
        taps = np.zeros((*weight.shape[:2], *size), dtype=weight.data.dtype)
        spread = (slice(None), slice(None), *(slice(None, None, d) for d in apart))
        taps[spread] = weight.data
        name = f"{node.out}.taps"
        values[name] = replace(weight, name=name, shape=taps.shape, data=taps)
        args = with_arguments(node, weight=ref(name), dilation=[1] * len(apart))
        nodes.append(replace(node, args=args, kwargs={}))
    return rebuild(graph, nodes, values)


def pad_with_zeros(graph: Graph) -> Graph:
    """Each padding with zeros: a convolution's own where it alone reads it and
    pads both sides alike, a concatenation with zeros otherwise."""
    nodes: list[Node] = []
    values = dict(graph.values)
    cat = torch.ops.aten.cat.default
    padded: dict[str, tuple[str, list[int]]] = {}  # a padding a convolution takes in
    for node in graph.nodes:
        if node.op == CONV and node.args[0] in padded:
            x, more = padded[node.args[0]]
            own = [p + q for p, q in zip(node.arguments()["padding"], more, strict=True)]
            nodes.append(
                replace(node, args=with_arguments(node, input=ref(x), padding=own), kwargs={})
            )
            continue
        a = node.arguments() if node.op == _PAD else {}
        if not a or a["value"] != 0 or min(a["pad"]) < 0:
            nodes.append(node)
            continue
        x, pad = str(a["self"]), list(a["pad"])  # the last axis' pair first
        sides = [(pad[i], pad[i + 1]) for i in range(0, len(pad), 2)]
        reader = sole(graph, node.out, CONV)
        spatial = len(values[x].shape) - 2
        # a transposed convolution's padding crops its result
        pads = reader is not None and not reader.arguments()["transposed"]
        if reader is not None and pads and reader.args[0] == node.out:
            amounts = [before for before, _ in sides[::-1]]
            if len(sides) <= spatial and all(p == q for p, q in sides):
                padded[node.out] = (x, [0] * (spatial - len(sides)) + amounts)
                continue
        some = [(axis, p) for axis, p in enumerate(sides, 1) if any(p)]
        for i, (axis, (before, after)) in enumerate(some, 1):
            shape = list(values[x].shape)
            parts = [ref(x)]
            for side, count in (("before", before), ("after", after)):
                if not count:
                    continue
                zero = f"{node.out}.{side}{axis}"
                size = tuple(count if d == len(shape) - axis else n for d, n in enumerate(shape))
                values[zero] = Value(zero, size, "const", np.zeros(size))
                parts.insert(0 if side == "before" else len(parts), ref(zero))
            shape[-axis] += before + after
            x = node.out if i == len(some) else f"{node.out}.padded{i}"
            values[x] = replace(values[node.out], name=x, shape=tuple(shape))
            args = (parts, len(shape) - axis)
            nodes.append(Node(x, "aten.cat.default", cat, args, x, scope=node.scope))
        if not some:
            alias = torch.ops.aten.alias.default
            nodes.append(Node(node.name, "aten.alias.default", alias, (ref(x),), node.out))
    return rebuild(graph, nodes, values)


def _pair(sizes: Any) -> list[int]:
    sizes = list(sizes) if isinstance(sizes, list | tuple) else [sizes]
    return sizes * 2 if len(sizes) == 1 else sizes


def norm_to_affine(graph: Graph) -> Graph:
    """Each inference BatchNorm that does not follow a convolution (whose
    kernel folds it) as ``x * scale + shift``, one constant of each a channel."""
    nodes: list[Node] = []
    values = dict(graph.values)
    aten = torch.ops.aten
    for node in graph.nodes:
        terms = batch_norm_terms(graph, node) if node.op == BATCH_NORM else None
        source = graph.producer(node.args[0]) if terms is not None else None
        if terms is None or (source is not None and source.op == CONVOLUTION):
            nodes.append(node)
            continue
        shape = values[node.out].shape
        made = []
        for name, data in zip(("scale", "shift"), terms, strict=True):
            full = np.broadcast_to(data, shape[1:2]).reshape(-1, *(1,) * (len(shape) - 2))
            made.append(f"{node.out}.{name}")
            values[made[-1]] = Value(made[-1], full.shape, "const", np.ascontiguousarray(full))
        scaled = f"{node.out}.scaled"
        values[scaled] = replace(values[node.out], name=scaled)
        nodes += [
            Node(scaled, MUL, aten.mul.Tensor, (node.args[0], ref(made[0])), scaled,
                 scope=node.scope),
            Node(node.name, "aten.add.Tensor", aten.add.Tensor, (ref(scaled), ref(made[1])),
                 node.out, scope=node.scope),
        ]  # fmt: skip
    return rebuild(graph, nodes, values)


# --- a convolution over non-overlapping patches ----------------------------------------


def patchify_conv(graph: Graph, taken: Callable[[Graph, Node], bool]) -> Graph:
    """Each 2-d convolution with stride = kernel, no padding, dilation or
    groups, that no kernel takes as it is (``taken``), as
    ``x -> [B, h w, C kh kw]`` (index ops), a Linear with the weight
    flattened alike, and ``-> [B, O, h, w]`` (index ops)."""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        made = None
        if node.op == CONV and not taken(graph, node):
            made = _patchify(graph, node, values)
        nodes += made if made is not None else [node]
    return rebuild(graph, nodes, values)


def _patchify(graph: Graph, node: Node, values: dict[str, Value]) -> list[Node] | None:
    a = node.arguments()
    w = graph.values[a["weight"]]
    x, bias, out = a["input"], a["bias"], node.out
    if w.data is None or len(w.shape) != 4 or a["transposed"] or a["groups"] != 1:
        return None
    o, c, kh, kw = w.shape
    if list(a["stride"]) != [kh, kw] or any(a["padding"]) or any(d != 1 for d in a["dilation"]):
        return None
    b, _, height, width = graph.values[x].shape
    if height % kh or width % kw or (kh, kw) == (1, 1):
        return None
    h, wd = height // kh, width // kw
    flat = f"{a['weight']}.patches"
    values[flat] = Value(flat, (o, c * kh * kw), w.kind, w.data.reshape(o, -1), w.target)
    names = [f"{out}.{step}" for step in ("blocks", "order", "patches", "linear", "grid")]
    shapes = [(b, c, h, kh, wd, kw), (b, h, wd, c, kh, kw), (b, h * wd, c * kh * kw),
              (b, h * wd, o), (b, h, wd, o)]  # fmt: skip
    for name, shape in zip(names, shapes, strict=True):
        values[name] = Value(name, shape, "node")
    aten = torch.ops.aten
    at: dict[str, Any] = {"scope": node.scope}
    blocks, order, patches, linear, grid = names
    return [
        Node(blocks, "aten.view.default", aten.view.default, (ref(x), list(shapes[0])), blocks, **at),
        Node(order, "aten.permute.default", aten.permute.default,
             (ref(blocks), [0, 2, 4, 1, 3, 5]), order, **at),
        Node(patches, "aten.reshape.default", aten.reshape.default,
             (ref(order), list(shapes[2])), patches, **at),
        Node(linear, LINEAR, aten.linear.default,
             (ref(patches), ref(flat), None if bias is None else ref(bias)), linear, **at),
        Node(grid, "aten.view.default", aten.view.default, (ref(linear), list(shapes[4])), grid, **at),
        Node(out, "aten.permute.default", aten.permute.default, (ref(grid), [0, 3, 1, 2]), out, **at),
    ]  # fmt: skip
