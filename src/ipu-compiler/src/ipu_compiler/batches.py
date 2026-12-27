"""A batch of images (observation frames, cameras) one image at a time: the
convolution, pooling and GroupNorm kernels take one. Each such op, and each
element-wise op on its result, becomes one op an image; an image is a slice of
its batch, and the results are concatenated where another op reads the batch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch

from ipu_compiler.capture import Graph, Node, Value, ref

__all__ = ["one_image_at_a_time"]

#: The batches split, at most: a step (and a program's tables) an image.
LARGEST = 8

#: Ops whose kernels take one image.
_IMAGE_OPS = frozenset({
    "aten.convolution.default",
    "aten.group_norm.default", "aten.max_pool2d_with_indices.default", "aten.avg_pool2d.default",
    "aten.upsample_bilinear2d.vec", "aten.upsample_nearest2d.vec", "aten.mean.dim",
})  # fmt: skip
#: Ops that keep an axis 0 of images: split where what they read is.
_KEEPS_IMAGES = frozenset({
    "aten.relu.default", "aten.silu.default", "aten.mish.default", "aten.gelu.default",
    "aten.tanh.default", "aten.sigmoid.default", "aten.elu.default", "aten.hardtanh.default",
    "aten.softplus.default", "aten.add.Tensor", "aten.mul.Tensor",
    "aten._native_batch_norm_legit_no_training.default",
})  # fmt: skip


def one_image_at_a_time(graph: Graph) -> Graph:
    """``graph`` with each image op on 2 to :data:`LARGEST` images split."""
    if not any(_splits(graph, n) for n in graph.nodes):
        return graph
    return _Splitting(graph).run()


def _splits(graph: Graph, node: Node) -> bool:
    if node.op not in _IMAGE_OPS or node.item not in (None, 0):
        return False
    shape, out = graph.values[node.args[0]].shape, graph.values[node.out].shape
    others = node.reads[1:]
    if node.op == "aten.mean.dim" and (
        _over_images(node, len(shape)) or _squares(graph, node) or sum(n > 1 for n in out[1:]) != 1
    ):
        return False  # over the images, an RMSNorm's mean, or not one row an image
    constant = all(graph.values[v].kind in ("param", "const") for v in others)
    return len(shape) > 2 and 1 < shape[0] <= LARGEST and out[:1] == shape[:1] and constant


def _over_images(mean: Node, rank: int) -> bool:
    """Whether ``mean`` reduces axis 0 (no axes named: every one)."""
    axes = mean.arguments()["dim"]
    return not axes or 0 in {axis % rank for axis in axes}


def _squares(graph: Graph, mean: Node) -> bool:
    """Whether ``mean`` is of ``x ** 2`` or ``x * x``."""
    of = graph.producer(mean.args[0])
    if of is None:
        return False
    return of.op == "aten.pow.Tensor_Scalar" or (
        of.op == "aten.mul.Tensor" and len(set(of.reads)) == 1
    )


class _Splitting:
    def __init__(self, graph: Graph) -> None:
        self.graph, self.values = graph, dict(graph.values)
        self.nodes: list[Node] = []
        self.parts: dict[str, list[str]] = {}  # a value -> its images
        self.whole: set[str] = set()  # split values whose concatenation is made

    def run(self) -> Graph:
        for node in self.graph.nodes:
            if _splits(self.graph, node) or self._follows(node):
                self._split(node)
                continue
            for value in node.reads:
                self._join(value)
            self.nodes.append(node)
        for value in self.graph.results:
            self._join(value)
        graph = replace(self.graph, nodes=self.nodes, values=self.values)
        return graph.pruned()

    def _follows(self, node: Node) -> bool:
        """Whether ``node`` works on the images of a split value one by one."""
        if node.op not in _KEEPS_IMAGES or node.item not in (None, 0):
            return False
        if not any(v in self.parts for v in node.reads):
            return False
        shape = self.graph.values[node.out].shape
        images = {self._images(v, shape) for v in node.reads}
        return False not in images

    def _images(self, value: str, shape: Sequence[int]) -> bool:
        """Whether ``value`` has an axis 0 of ``shape``'s images, or one image for
        all: of lower rank only if it is not split itself, as its images then
        lie along a later axis of ``shape``."""
        own = self.graph.values[value].shape
        if len(own) < len(shape):
            return value not in self.parts
        return own[0] in (1, shape[0])

    def _split(self, node: Node) -> None:
        shape = self.values[node.out].shape
        made = []
        for i in range(shape[0]):
            out = f"{node.out}.image{i}"
            args = tuple(  # an image op's weights may be as many as the images
                a if k and node.op in _IMAGE_OPS else self._part(a, i, shape)
                for k, a in enumerate(node.args)
            )
            self.values[out] = replace(self.values[node.out], name=out, shape=(1, *shape[1:]))
            self.nodes.append(replace(node, name=out, out=out, args=args))
            made.append(out)
        self.parts[node.out] = made

    def _part(self, arg: Any, i: int, shape: Sequence[int]) -> Any:
        """Argument ``arg`` of the op on image ``i``."""
        if not isinstance(arg, str) or arg not in self.values:
            return arg
        value = self.values[arg]
        if arg not in self.parts and (len(value.shape) < len(shape) or value.shape[0] != shape[0]):
            return arg  # one for every image
        if arg not in self.parts:
            self.parts[arg] = [self._slice(value, k) for k in range(shape[0])]
            self.whole.add(arg)
        return ref(self.parts[arg][i])

    def _slice(self, value: Value, i: int) -> str:
        out = f"{value.name}.image{i}"
        shape = (1, *value.shape[1:])
        if value.data is not None:
            self.values[out] = replace(value, name=out, shape=shape, data=value.data[i : i + 1])
            return out
        self.values[out] = replace(value, name=out, shape=shape, kind="node")
        target = torch.ops.aten.slice.Tensor
        args = (ref(value.name), 0, i, i + 1)
        self.nodes.append(Node(out, "aten.slice.Tensor", target, args, out))
        return out

    def _join(self, value: str) -> None:
        """Make ``value`` itself, once, if only its images are there."""
        if value not in self.parts or value in self.whole:
            return
        self.whole.add(value)
        parts = [ref(p) for p in self.parts[value]]
        self.nodes.append(Node(value, "aten.cat.default", torch.ops.aten.cat.default,
                               (parts, 0), value))  # fmt: skip
