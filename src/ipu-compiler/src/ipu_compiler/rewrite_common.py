"""What legalisation's rules share (:mod:`ipu_compiler.rewrite`): the ops
they name, rebuilding a graph, and what a value is made of.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from ipu_compiler.capture import Graph, Node, Value
from ipu_compiler.host import host_eval
from ipu_compiler.patterns.core import PATTERNS
from ipu_compiler.storage import ALIAS_OPS

__all__ = [
    "ADD",
    "AVG_POOL",
    "CONV",
    "LINEAR",
    "MUL",
    "NEAREST",
    "SDPA",
    "alias_ids",
    "host_made",
    "rebuild",
    "with_arguments",
]

SDPA = "aten.scaled_dot_product_attention.default"
NEAREST = "aten.upsample_nearest2d.vec"
AVG_POOL = "aten.avg_pool2d.default"
CONV = "aten.convolution.default"
LINEAR = "aten.linear.default"
ADD = "aten.add.Tensor"
MUL = "aten.mul.Tensor"


def rebuild(graph: Graph, nodes: list[Node], values: dict[str, Value]) -> Graph:
    live = {v for n in nodes for v in (n.out, *n.reads)}
    live |= graph.given | graph.results
    kept = {name: v for name, v in values.items() if name in live}
    return replace(graph, values=kept, nodes=nodes)


def with_arguments(node: Node, **changed: Any) -> tuple[Any, ...]:
    """``node``'s arguments, all positional, ``changed`` replaced."""
    return tuple(changed.get(name, value) for name, value in node.arguments().items())


def host_made(graph: Graph, value: str) -> bool:
    """Whether an op no kernel computes (a time embedding's sin, cos) makes ``value``."""
    node = graph.producer(value)
    if node is None or node.op in ALIAS_OPS:
        return False
    return not any(node.op in p.anchors for p in PATTERNS)


def alias_ids(graph: Graph, tree: Sequence[Node], root: str) -> dict[str, np.ndarray]:
    """Each index op's result as flat indices (from 0) into ``root``."""
    shape = graph.values[root].shape
    held = {root: torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)}
    for n in tree:
        held[n.out] = host_eval(n, held)
    return {n.out: np.rint(held[n.out].numpy()).astype(np.int64) for n in tree}
