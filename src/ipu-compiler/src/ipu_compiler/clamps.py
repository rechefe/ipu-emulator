"""Piecewise-linear activations as the two the hardware has: ``clamp``,
``hardtanh`` and ``leaky_relu`` in terms of ReLU (``max(x, 0)``) and ReLU6
(``x`` between 0 and 6), a product and a sum before and after, which
``affine_act_rows`` fuses. ``hardswish`` and ``hardsigmoid`` capture as clamps."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import torch

from ipu_compiler.capture import Graph, Node, Value, ref
from ipu_compiler.patterns.core import number, sole

__all__ = ["CLAMPS", "relu_clamps"]

_CLAMP, _TANH, _LEAKY = "aten.clamp.default", "aten.hardtanh.default", "aten.leaky_relu.default"
#: What the rule rewrites (capture keeps them whole).
CLAMPS = (_CLAMP, _TANH, _LEAKY)
#: The largest bound rewritten: ``x`` is shifted by it and back, which costs an
#: absolute error of the bound's rounding (about 1e-4 here in FP32).
_LARGEST = 1000.0


def relu_clamps(graph: Graph) -> Graph:
    """Each clamp between numbers and each leaky ReLU, by ReLU or ReLU6."""
    nodes: list[Node] = []
    values = dict(graph.values)
    merged: set[str] = set()
    for node in graph.nodes:
        if node.name in merged:
            continue
        if node.op == _LEAKY:
            nodes += _leaky(node, values)
            continue
        bounds = _bounds(graph, node)
        if bounds is None:
            nodes.append(node)
            continue
        after = sole(graph, node.out)
        more = None if after is None else _bounds(graph, after)
        if after is not None and more is not None and _joined(bounds, more):
            merged.add(after.name)
            node = replace(after, args=node.args)
            bounds = (max(bounds[0], more[0]), min(bounds[1], more[1]))
        nodes += _clamp(node, *bounds, values)
    kept = {v for n in nodes for v in (n.out, *n.reads)} | graph.given | graph.results
    return replace(graph, nodes=nodes, values={k: v for k, v in values.items() if k in kept})


def _bounds(graph: Graph, node: Node) -> tuple[float, float] | None:
    """``node``'s bounds, infinite where it has none, if they are numbers the
    rule takes: ordered, and small enough to shift by."""
    if node.op not in (_CLAMP, _TANH) or not graph.values[node.out].floating:
        return None
    a = node.arguments()
    given = (a["min"], a["max"]) if node.op == _CLAMP else (a["min_val"], a["max_val"])
    low, high = (default if v is None else number(graph, v)
                 for v, default in zip(given, (-math.inf, math.inf), strict=True))  # fmt: skip
    if low is None or high is None or not low < high:
        return None
    finite = [abs(b) for b in (low, high) if math.isfinite(b)]
    return (low, high) if finite and max(finite) <= _LARGEST else None


def _joined(first: tuple[float, float], then: tuple[float, float]) -> bool:
    """Whether two clamps in a row are the one between the tighter bounds."""
    return max(first[0], then[0]) < min(first[1], then[1])


def _maker(node: Node, values: dict[str, Value], made: list[Node]) -> Callable[..., str]:
    """``step(kind, x, *numbers)`` adds an op on ``x`` and names its result."""
    aten = torch.ops.aten
    ops = {"mul": aten.mul.Tensor, "add": aten.add.Tensor, "relu": aten.relu.default,
           "relu6": aten.hardtanh.default}  # fmt: skip

    def step(kind: str, *args: object, last: bool = False, **kwargs: object) -> str:
        out = node.out if last else f"{node.out}.{len(made)}"
        if not last:
            values[out] = replace(values[node.out], name=out)
        target = ops[kind]
        op = str(target)
        made.append(Node(out, op, target, args, out, kwargs, scope=node.scope))
        return ref(out)

    return step


def _clamp(node: Node, low: float, high: float, values: dict[str, Value]) -> list[Node]:
    made: list[Node] = []
    step = _maker(node, values, made)
    x = node.args[0]
    if (low, high) == (0, math.inf):
        step("relu", x, last=True)
    elif (low, high) == (0, 6):
        step("relu6", x, 0.0, 6.0, last=True)
    elif high == math.inf:  # low + relu(x - low)
        step("add", step("relu", step("add", x, -low)), low, last=True)
    elif low == -math.inf:  # high - relu(high - x)
        turned = step("mul", x, -1.0)
        over = step("relu", turned if high == 0 else step("add", turned, high))
        back = step("mul", over, -1.0, last=high == 0)
        if high != 0:
            step("add", back, high, last=True)
    else:  # low + w relu6((x - low) / w), w = (high - low) / 6
        unit = (high - low) / 6
        scaled = x if unit == 1 else step("mul", x, 1 / unit)
        shifted = scaled if low == 0 else step("add", scaled, -low / unit)
        held = step("relu6", shifted, 0.0, 6.0)
        back = held if unit == 1 else step("mul", held, unit, last=low == 0)
        if low != 0:
            step("add", back, low, last=True)
    return made


def _leaky(node: Node, values: dict[str, Value]) -> list[Node]:
    """``relu((1 - a) x) + a x``: ``x`` above 0, ``a x`` below."""
    made: list[Node] = []
    step = _maker(node, values, made)
    a = node.arguments()
    slope, x = float(a["negative_slope"]), a["self"]
    if slope >= 1:
        return [node]
    above = step("relu", step("mul", x, 1 - slope))
    step("add", above, x, last=True, alpha=slope)
    return made
