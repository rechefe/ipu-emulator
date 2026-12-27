"""``act(s x + c)`` on ``affine_act_rows``: an activation on its own (no kernel
before it fuses it), adaLN's ``modulate``, FiLM, a (de)normalize, a number
added. ``s`` and ``c`` are a number, or one element a channel, of the whole
tensor or of each entry of its first axis; the channels are the last axis or
axis 1."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.core import (
    MUL_READS,
    Binding,
    Match,
    Reject,
    View,
    const,
    number,
    pattern,
    shape_of,
    sole,
)

ADD, MUL, EXP = "aten.add.Tensor", "aten.mul.Tensor", "aten.exp.default"

#: Activations with no parameter, by ``affine_act_rows``' code (``ACTIVATE.EXACT``'s id).
_PLAIN = {
    "aten.relu.default": 1,
    "aten.sigmoid.default": 3,
    "aten.tanh.default": 4,
    "aten.silu.default": 11,
    "aten.mish.default": 13,
}
#: What the pattern reads of the activations it covers (:func:`code_of`).
ACT_READS: dict[str, tuple[str, ...]] = {
    **{op: ("self",) for op in _PLAIN},
    EXP: ("self",),
    "aten.gelu.default": ("self", "approximate"),
    "aten.hardtanh.default": ("self", "min_val", "max_val"),
    "aten.elu.default": ("self", "alpha", "scale", "input_scale"),
    "aten.softplus.default": ("self", "beta", "threshold"),
}
_EXP2 = 8
#: The ``act`` codes (none among them) with ``act(0) = 0``.
ZERO_AT_ZERO = frozenset({0, 1, 2, 4, 5, 7, 11, 13, 14})


def code_of(node: Node) -> int | None:
    """``node``'s ``act`` code, if the kernel computes it (``exp``: ``exp2``
    of its input times ``log2 e``)."""
    a = node.arguments() if node.op in ACT_READS else {}
    if node.op == "aten.gelu.default":
        return {"none": 5, "tanh": 14}.get(a["approximate"])
    if node.op == "aten.hardtanh.default":
        return 2 if (a["min_val"], a["max_val"]) == (0, 6) else None
    if node.op == "aten.elu.default":
        return 7 if (a["alpha"], a["scale"], a["input_scale"]) == (1, 1, 1) else None
    if node.op == "aten.softplus.default":
        return 6 if a["beta"] == 1 and a["threshold"] >= 20 else None
    return _EXP2 if node.op == EXP else _PLAIN.get(node.op)


@dataclass(frozen=True)
class _Order:
    """``x`` as ``batch`` groups of ``[tokens, C]`` rows, ``C`` its ``axis``."""

    shape: tuple[int, ...]
    axis: int
    batch: int

    @property
    def channels(self) -> int:
        return self.shape[self.axis]

    @property
    def tokens(self) -> int:
        return math.prod(self.shape) // (self.channels * self.batch)

    @property
    def grouped(self) -> bool:
        """Whether the same rows are also one group (else axis 0 is before the
        channels': each entry's rows are a group)."""
        return self.axis == len(self.shape) - 1

    def view(self, a: np.ndarray) -> np.ndarray:
        return np.moveaxis(a, self.axis, -1).reshape(-1, self.channels)

    def rows(self, a: np.ndarray) -> np.ndarray:
        """A factor or a term as ``[batch, C]``, one row a group."""
        return np.broadcast_to(a.reshape(-1, self.channels), (self.batch, self.channels))

    def takes(self, shape: tuple[int, ...]) -> bool:
        """Whether a tensor of ``shape`` against ``x`` is one row a group."""
        full = (1,) * (len(self.shape) - len(shape)) + shape
        if len(full) != len(self.shape) or full[self.axis] != self.channels:
            return False
        rest = [n for i, n in enumerate(full) if i not in (0, self.axis)]
        return max(rest, default=1) == 1 and (self.axis == 0 or full[0] in (1, self.batch))


def _orders(shape: tuple[int, ...]) -> Iterator[_Order]:
    if not shape:  # a number the call is given: no channel, no row
        return
    for axis in dict.fromkeys((1, len(shape) - 1) if len(shape) > 2 else (len(shape) - 1,)):
        for batch in dict.fromkeys((1, shape[0] if axis else 1)):
            if axis == len(shape) - 1 or shape[0] in (1, batch):
                yield _Order(shape, axis, batch)


def one_row(graph: Graph, value: str, shape: tuple[int, ...]) -> bool:
    """Whether ``value`` against a tensor of ``shape`` is a number or one element
    a channel (of each entry of axis 0): this kernel's ``s`` or ``c``."""
    own = shape_of(graph, value)
    return number(graph, value) is not None or any(o.takes(own) for o in _orders(shape))


@dataclass(frozen=True)
class _Affine:
    """``x`` and what is done to it: ``x s + c`` (``None``: 1 and 0), each a
    number, an array (a parameter times one) or a value's name."""

    x: str
    s: object = None
    c: object = None
    nodes: tuple[Node, ...] = ()

    @property
    def fixed(self) -> bool:
        """``s`` and ``c`` known when compiling: a number may multiply them."""
        return not isinstance(self.s, str) and not isinstance(self.c, str)

    def times(self, by: float) -> _Affine:
        s = by if self.s is None else self.s * by  # type: ignore[operator]
        return replace(self, s=s, c=None if self.c is None else self.c * by)  # type: ignore[operator]


def _operand(graph: Graph, value: object, by: float = 1.0) -> object:
    """``value`` times ``by`` as a number, an array, or (``by`` 1) its name;
    ``None`` when it is a computed tensor to be scaled."""
    n = number(graph, value)
    if n is not None:
        return n * by
    data = graph.values[str(value)].data
    if data is not None and by != 1:
        return data * by
    return value if by == 1 else None


def _is_result_shape(graph: Graph, node: Node, value: str) -> bool:
    """Whether ``value`` is the operand of ``node`` its result has the shape of."""
    return shape_of(graph, value) == shape_of(graph, node.out)


def _starts(graph: Graph, node: Node) -> Iterator[_Affine]:
    """``node``, a product or a sum, as ``x s`` or ``x s + c``, ``x`` either operand."""
    a = node.arguments()
    alpha = a.get("alpha", 1)
    for x, other, mine, its in (
        (a["self"], a["other"], 1, alpha),
        (a["other"], a["self"], alpha, 1),
    ):
        if (
            not isinstance(x, str)
            or not _is_result_shape(graph, node, x)
            or graph.values[x].data is not None
        ):
            continue
        given = _operand(graph, other, its)
        if given is None:
            continue
        if node.op == MUL:
            yield _Affine(x, given, None, (node,))
        else:
            yield _Affine(x, None if mine == 1 else mine, given, (node,))


def _then_added(graph: Graph, affine: _Affine) -> _Affine | None:
    """``affine``, a product, with the sum that alone reads it."""
    out = affine.nodes[-1].out
    add = sole(graph, out, ADD)
    if add is None or not _is_result_shape(graph, add, out):
        return None
    a = add.arguments()
    mine, other, its = (
        (1, a["other"], a["alpha"]) if a["self"] == out else (a["alpha"], a["self"], 1)
    )
    given = _operand(graph, other, its)
    if mine != 1 or given is None or other == out:
        return None
    return replace(affine, c=given, nodes=(*affine.nodes, add))


@pattern(
    "affine_act_rows",
    [ADD, MUL, *ACT_READS],
    reads={ADD: ("self", "other", "alpha"), **MUL_READS, **ACT_READS},
    priority=20,
)
def affine_act(graph: Graph, node: Node) -> list[Match] | Reject:
    """``act(x s + c)``: the product, the sum and the activation, each there or not."""
    if node.op in ACT_READS:
        code = code_of(node)
        if code is None:
            return Reject(f"{node.op} with these arguments is no activation of the kernel's")
        return _matches(graph, _Affine(str(node.args[0])), node, code)
    found: list[Match] = []
    for start in _starts(graph, node):
        added = _then_added(graph, start) if node.op == MUL else None
        for affine in (added, start):
            if affine is None:
                continue
            act = sole(graph, affine.nodes[-1].out)
            code = code_of(act) if act is not None else None
            if act is not None and code is not None:
                found += _matches(graph, affine, act, code)
            found += _matches(graph, affine, None, 0)
    return found or Reject("no x s + c, s and c a number or one row a channel (or a batch's)")


def _matches(graph: Graph, affine: _Affine, act: Node | None, code: int) -> list[Match]:
    if act is not None and act.op == EXP:
        if not affine.fixed:
            return []
        affine = affine.times(math.log2(math.e))
    nodes = (*affine.nodes, *(() if act is None else (act,)))
    out = nodes[-1].out
    shape = shape_of(graph, affine.x)
    matches = []
    for order in _orders(shape):
        s, c = (_bound(graph, order, t, v) for t, v in (("s", affine.s), ("c", affine.c)))
        if s is None or c is None:
            continue
        if order.batch > 1 and order.grouped and not _per_batch(graph, order, affine):
            continue  # one group of all the rows does
        shift = affine.c is not None
        params = {"tokens": order.tokens, "features": order.channels, "act": code, "shift": shift}
        if order.batch > 1:
            params["batch"] = order.batch
        view: View = order.view
        label = "x" + (" s" if affine.s is not None else "") + (" + c" if shift else "")
        label = f"{act.op.split('.')[1]}({label})" if act is not None else label
        matches.append(
            Match(
                "affine_act_rows",
                params,
                tuple(n.name for n in nodes),
                (Binding("x", affine.x, view), s, *((c,) if shift else ())),
                (Binding("out", out, view),),
                f"{label}, {order.channels} x{order.batch * order.tokens}",
            )
        )
    return matches


def _bound(graph: Graph, order: _Order, tensor: str, value: object) -> Binding | None:
    """``value`` as the kernel's ``s`` or ``c``; ``None`` when it is not one row a group."""
    if value is None or isinstance(value, int | float):
        fill = {"s": 1.0, "c": 0.0}[tensor] if value is None else float(value)
        return const(tensor, np.full((order.batch, order.channels), fill))
    if isinstance(value, np.ndarray):
        return const(tensor, order.rows(value)) if order.takes(value.shape) else None
    shape = shape_of(graph, value)
    if not order.takes(shape):
        return None
    if graph.values[str(value)].data is None and math.prod(shape) != order.batch * order.channels:
        return None  # one computed row for several groups: they would each need a copy
    return Binding(tensor, str(value), order.rows)


def _per_batch(graph: Graph, order: _Order, affine: _Affine) -> bool:
    """Whether ``s`` or ``c`` differs between the groups (else one group does)."""
    given = [v.shape if isinstance(v, np.ndarray) else shape_of(graph, v)
             for v in (affine.s, affine.c) if isinstance(v, str | np.ndarray)]  # fmt: skip
    return any(math.prod(s) == order.batch * order.channels for s in given)
