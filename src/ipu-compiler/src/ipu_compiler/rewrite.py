"""Legalisation. Rewrite the graph into ops the kernels take one at
a time, before selection (as MLIR's decomposition patterns and XLA's
expanders run before instruction selection). Each rule keeps the graph's
values: the rewritten graph computes what the original did, on the host
too (:func:`legalize`'s result runs on :func:`~ipu_compiler.host.host_eval`).
A value a rule makes is named after its source with a ``.``, which no
captured name has (they are Python identifiers): it never takes a model's name.

The rules, by topic in :mod:`~ipu_compiler.rewrite_conv`,
:mod:`~ipu_compiler.rewrite_attention` and :mod:`~ipu_compiler.rewrite_linear`:

* :func:`~ipu_compiler.caches.cache_writes`: the update of a cache the module
  writes in place, at positions along one axis, is one op;
* :func:`one_spelling`: ``x - y`` is an add (``alpha`` -1), ``x / c`` a product,
  ``x * 1`` nothing, and an op with a number (``add.Scalar``) the tensor op it is;
* :func:`~ipu_compiler.idioms.fuse_attention`, :func:`~ipu_compiler.idioms.fuse_gelu`:
  attention and GELU a model spells out in matrix products and powers are
  those ops;
* :func:`~ipu_compiler.idioms.fuse_l2_norm`: ``normalize`` is a weighted RMSNorm;
* :func:`upsample_to_views`: nearest upsampling by whole numbers repeats rows and
  columns: index ops;
* :func:`pool_to_convolution`: an average pooling is a depthwise convolution with
  one weight, or the mean of the whole map;
* :func:`~ipu_compiler.batches.one_image_at_a_time`: the image ops of a small
  batch, an image each;
* :func:`whole_operands`: a sum's computed operand that repeats along leading
  axes is expanded first (an index op, for a kernel to copy);
* :func:`~ipu_compiler.clamps.relu_clamps`: a clamp between numbers and a leaky
  ReLU are ReLU or ReLU6 of a scaled, shifted input (hardswish captures as clamps);
* :func:`norm_to_affine`: an inference BatchNorm no convolution folds is a product
  and a sum;
* :func:`finite_masks`: the ``-inf`` a mask puts in a softmax is a finite score
  whose weight is 0 too (a kernel's input holds no infinity), a run-time mask's
  by a clamp on the host;
* :func:`shared_preparation`: a value the host makes for several layers alike (a
  mask's numbers, a position's rotary rows) is made once;
* :func:`product_to_linear`: a matrix product with a constant matrix
  (``mm``, ``addmm``: GPT-2's ``Conv1D``) is a Linear, its weight transposed;
* :func:`unflatten_linear`: a Linear between a view that flattens its input's
  leading axes and one that restores them needs neither: its readers (an
  activation, a residual add) then follow it, for the patterns to fuse;
* :func:`linear_of_parts`: a Linear of a concatenation of narrow features (no
  kernel joins two parts within a row) is the sum of a Linear of each part;
* :func:`dense_groups`: a convolution in groups is a dense one, its weights
  between groups 0 (no kernel takes groups but one filter a channel);
  :func:`dense_dilation`: a dilated one has zeros between its taps;
* :func:`pad_with_zeros`: a padding is its convolution's, or a concatenation
  with zeros; :func:`select_to_slices`: a roll is a concatenation of slices;
* :func:`pair_concatenations`: a concatenation of three parts or more is
  concatenations of two (the concat kernels');
* :func:`split_to_slices`: each part of a ``split_with_sizes`` is a slice of
  its input: an index op, which moves no data where the part is rows of it;
* :func:`expand_attention`: ``scaled_dot_product_attention`` becomes the
  IPU's three attention ops (:mod:`ipu_compiler.ops`), one per program; K and
  V heads a model repeats for Q's (``repeat_kv``) are read once each (not
  where Q broadcasts against K and V, or for a scale that is not positive);
* :func:`split_linear`: a Linear whose readers each take a disjoint block of
  its output features (a fused q|k|v projection, unbound into q, k and v)
  becomes one Linear per block, so each block is stored as its own reader
  takes it (Q token-major, K and V channel-major); each reader's index ops
  become one ``as_strided`` view of its block. A block that is a range of
  the fused output (FiLM's scale | bias) is split too: past the first, it
  would be a table starting mid-buffer, which the hardware has not. A
  ReLU or Mish only the Linear reads is computed once per block, so each block's
  Linear fuses it;
* :func:`patchify_conv`: a convolution whose stride is its kernel (ViT's
  16x16 patch embedding), which no convolution kernel takes, is a
  permutation of its input into patches and a Linear: index ops, then
  ``linear_tm`` (one a kernel takes stays a convolution, its BatchNorm and
  activation fused);

A rule that does not apply leaves the node as it is, for the patterns (a
convolution that overlaps its patches) or the host (attention with dropout,
or a mask of each head's or batch's own) to take.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch

import ipu_compiler.ops  # noqa: F401 -- registers torch.ops.ipu.*
from ipu_compiler.batches import one_image_at_a_time
from ipu_compiler.caches import cache_writes
from ipu_compiler.capture import Graph, Node, ref
from ipu_compiler.clamps import CLAMPS, relu_clamps
from ipu_compiler.idioms import fuse_attention, fuse_gelu, fuse_l2_norm, fuse_layer_norm
from ipu_compiler.patterns import preserved as covered
from ipu_compiler.patterns.core import number, op_overload
from ipu_compiler.rewrite_attention import expand_attention, finite_masks, shared_preparation
from ipu_compiler.rewrite_common import AVG_POOL, CONV, MUL, NEAREST, SDPA, rebuild, with_arguments
from ipu_compiler.rewrite_conv import (
    dense_dilation,
    dense_groups,
    norm_to_affine,
    pad_with_zeros,
    patchify_conv,
    pool_to_convolution,
    upsample_to_views,
)
from ipu_compiler.rewrite_linear import (
    linear_of_parts,
    pair_concatenations,
    product_to_linear,
    select_to_slices,
    split_linear,
    split_to_slices,
    unflatten_linear,
)
from ipu_compiler.selection import takes

__all__ = [
    "dense_dilation",
    "dense_groups",
    "expand_attention",
    "finite_masks",
    "legalize",
    "linear_of_parts",
    "norm_to_affine",
    "one_spelling",
    "patchify_conv",
    "preserved",
    "pad_with_zeros",
    "pair_concatenations",
    "pool_to_convolution",
    "product_to_linear",
    "select_to_slices",
    "shared_preparation",
    "split_linear",
    "split_to_slices",
    "unflatten_linear",
    "upsample_to_views",
    "whole_operands",
]


def legalize(graph: Graph, registry: Any, fmt: str) -> Graph:
    """``graph`` with every rule applied, in order: one spelling an op, the idioms, the
    Linears and the index ops first, for :func:`split_linear` to see them, and
    attention expanded; a convolution is patchified only where none of ``registry``'s kernels takes
    it in ``fmt``."""
    graph = fuse_layer_norm(fuse_l2_norm(one_spelling(cache_writes(graph))))
    graph = select_to_slices(pad_with_zeros(graph))
    graph = dense_dilation(dense_groups(pool_to_convolution(upsample_to_views(graph))))
    graph = one_image_at_a_time(patchify_conv(graph, _one_image))
    graph = whole_operands(relu_clamps(norm_to_affine(graph)))
    graph = finite_masks(fuse_gelu(fuse_attention(graph)))
    graph = split_to_slices(unflatten_linear(product_to_linear(graph)))
    graph = pair_concatenations(linear_of_parts(graph))
    graph = shared_preparation(split_linear(expand_attention(graph)))
    return patchify_conv(graph, lambda g, n: takes(g, registry, fmt, n))


def _one_image(graph: Graph, node: Node) -> bool:
    return graph.values[node.args[0]].shape[0] == 1


def preserved() -> list[Any]:
    """The ATen overloads capture keeps whole: the ones a rule rewrites, and
    every one a pattern covers."""
    mine = [op_overload(op) for op in (SDPA, NEAREST, AVG_POOL, *CLAMPS)]
    return [*mine, *(op for op in covered() if op not in mine)]


# --- one op under another name ---------------------------------------------------------


_SCALAR = {f"aten.{op}.Scalar": op for op in ("add", "sub", "mul", "div")}
_SUB, _DIV = "aten.sub.Tensor", "aten.div.Tensor"


def one_spelling(graph: Graph) -> Graph:
    """Each op with a number as its ``.Tensor`` overload (which takes one),
    a convolution's sizes one an axis, each difference of two tensors as an add, each quotient by a number as a
    product, and no product with 1; of floating tensors only."""
    nodes: list[Node] = []
    same: dict[str, str] = {}  # the products with 1, each the value it is
    for given in graph.nodes:
        node = _spelled(graph, given.reading(same))
        if node.op == MUL and not graph.is_result(node.out):
            a, b = node.args
            x = a if number(graph, b) == 1 else b if number(graph, a) == 1 else None
            if _shaped(graph, x, node.out):
                same[node.out] = str(x)
                continue
        nodes.append(node)
    return rebuild(graph, nodes, dict(graph.values))


def _spelled(graph: Graph, node: Node) -> Node:
    aten = torch.ops.aten
    if node.op == CONV:
        return _full_rank(graph, node)
    if node.op in _SCALAR and graph.values[node.args[0]].floating:
        op = _SCALAR[node.op]
        node = replace(node, op=f"aten.{op}.Tensor", target=getattr(aten, op).Tensor)
    if node.op == _SUB and graph.values[node.out].floating:
        if all(isinstance(a, str) for a in node.args):
            alpha = {"alpha": -node.arguments()["alpha"]}
            return replace(node, op="aten.add.Tensor", target=aten.add.Tensor, kwargs=alpha)
    if node.op == _DIV and _shaped(graph, node.args[0], node.out):
        by = number(graph, node.args[1])
        if by:
            return replace(node, op=MUL, target=aten.mul.Tensor, args=(node.args[0], 1 / by))
    return node


def _full_rank(graph: Graph, conv: Node) -> Node:
    """``conv`` with a stride, padding, dilation (and output padding) an axis,
    where it gives one number for every axis."""
    a = conv.arguments()
    axes = len(graph.values[a["input"]].shape) - 2
    short = {n: list(a[n]) * axes for n in ("stride", "padding", "dilation", "output_padding")
             if len(a[n]) == 1 < axes}  # fmt: skip
    return replace(conv, args=with_arguments(conv, **short), kwargs={}) if short else conv


def _shaped(graph: Graph, a: object, out: str) -> bool:
    """Whether ``a`` is a floating tensor of ``out``'s shape."""
    v = graph.values[a] if isinstance(a, str) else None
    return v is not None and v.floating and v.shape == graph.values[out].shape


def whole_operands(graph: Graph) -> Graph:
    """Each sum's computed operand that repeats along leading axes, expanded."""
    nodes: list[Node] = []
    values = dict(graph.values)
    for node in graph.nodes:
        if node.op == "aten.add.Tensor":
            shape = values[node.out].shape
            for value in dict.fromkeys(node.reads):
                own = values[value].shape
                held = math.prod(own[:-1]) if own else 0
                repeats = own != shape and own[-1:] == shape[-1:] and held > 1
                rows = shape[len(shape) - len(own) :]
                first = next(
                    (i for i, (m, n) in enumerate(zip(own, rows, strict=True)) if m > 1), 0
                )
                if not repeats or values[value].data is not None or own[first:] != rows[first:]:
                    continue
                name = f"{node.out}.{value}"
                values[name] = replace(values[value], name=name, shape=shape, kind="node")
                expand = torch.ops.aten.expand.default
                nodes.append(Node(name, "aten.expand.default", expand,
                                  (ref(value), list(shape)), name, scope=node.scope))  # fmt: skip
                node = node.reading({value: name})
        nodes.append(node)
    return rebuild(graph, nodes, values)
