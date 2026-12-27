"""Elementwise ops over token rows: ``a + alpha b`` of two same-shape tensors,
its ReLU fused, on ``gated_residual_rows`` (gate ``alpha``); a product with
one factor a channel on ``channel_scale_rows`` (squeeze-excite's gate, its
sigmoid fused; layer scale), or with one number; a product of two, SwiGLU's
``silu(g) * u`` and any other gate's, on ``swiglu_gate``, in either row order (an element-wise kernel reads its
operands and writes its result in one order, whichever it is: the layout
pass picks the one the neighbours store)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.affine import ACT_READS, ZERO_AT_ZERO, code_of, one_row
from ipu_compiler.patterns.core import (
    MUL_READS,
    Binding,
    Match,
    Reject,
    View,
    const,
    following_act,
    laid,
    number,
    pattern,
    pixels,
    rows,
    shape_of,
    sole,
    token_orders,
)
from ipu_compiler.patterns.linear import columns
from ipu_isa.geometry import LANES

__all__ = ["ON_ROWS", "stored_as"]


def _whole(graph: Graph, value: str, shape: tuple[int, ...]) -> bool:
    """Whether ``value`` has ``shape``, or is a constant to repeat into it at
    compile time (not one that is another kernel's factor or term a channel)."""
    if shape_of(graph, value) == shape:
        return True
    return graph.values[value].data is not None and not one_row(graph, value, shape)


def _broadcast(view: View, shape: tuple[int, ...]) -> View:
    """``view`` of a value of ``shape``, or that broadcasts to it."""
    return lambda a: view(a if a.shape == shape else np.broadcast_to(a, shape))


#: The element-wise ops, each with its parameters for a table's rows and lanes.
ON_ROWS = {
    "gated_residual_rows": ("tokens", "features"),
    "swiglu_gate": ("channels", "tokens"),
    "channel_scale_rows": ("rows", "features"),
    "affine_act_rows": ("tokens", "features"),
}


def stored_as(graph: Graph, match: Match, wanted: np.ndarray) -> Match | None:
    """``match``, an element-wise step on whole rows, on the rows ``wanted`` (a
    storage of its result) instead: the operands stored alike. ``None`` for one with a factor or term a channel, or an activation that is
    not 0 at 0 where ``wanted`` has padding (its readers take that as 0)."""
    count, lanes = ON_ROWS[match.op]
    size = {count: len(wanted), lanes: LANES}
    if match.params.get("batch", 1) != 1:
        return None
    if match.op == "affine_act_rows" and not (wanted > 0).all():
        if match.params["shift"] or match.params["act"] not in ZERO_AT_ZERO:
            return None
    (out,) = match.outputs
    assert out.value is not None  # an output is a value of the graph
    shape = shape_of(graph, out.value)
    inputs: list[Binding] = []
    for b in match.inputs:
        if b.value is None:
            assert b.const is not None  # a binding has a value or a constant
            number = b.const.flat[0]
            if (b.const != number).any():
                return None
            inputs.append(const(b.tensor, np.full((*b.const.shape[:-1], LANES), number)))
        elif _whole(graph, b.value, shape):
            inputs.append(replace(b, view=_broadcast(laid(wanted), shape)))
        else:
            return None
    outputs = (replace(out, view=laid(wanted)),)
    label = f"{match.label.split(' ')[0]}, {len(wanted)} rows"
    return replace(match, params={**match.params, **size}, inputs=tuple(inputs), outputs=outputs,
                   label=label)  # fmt: skip


@pattern(
    "gated_residual_rows",
    ["aten.add.Tensor"],
    reads={"aten.add.Tensor": ("self", "other", "alpha"), "aten.relu.default": ("self",)},
)
def add(graph: Graph, node: Node) -> list[Match] | Reject:
    """``[relu](a + alpha b)`` of two same-shape tensors."""
    given = node.arguments()
    r, y = given["self"], given["other"]
    if not isinstance(r, str) or not isinstance(y, str):
        return Reject("add of a tensor and a scalar")
    shape = shape_of(graph, node.out)
    if not _whole(graph, r, shape) or not _whole(graph, y, shape):
        given_shapes = [list(shape_of(graph, t)) for t in (r, y)]
        return Reject("add of {} and {} (the kernel: two of one shape)".format(*given_shapes))
    relu = following_act(graph, node.out, (1,))

    def build(act: Node | None, view: View, tokens: int, features: int) -> Match:
        return Match(
            "gated_residual_rows",
            {"tokens": tokens, "features": features, "act": int(act is not None)},
            (node.name,) if act is None else (node.name, act.name),
            (
                Binding("y", y, _broadcast(view, shape)),
                Binding("r", r, _broadcast(view, shape)),
                const("gate", np.full(features, float(given["alpha"]))),
            ),
            (Binding("out", node.out if act is None else act.out, view),),
            f"add {features} x{tokens}" + ("" if act is None else " -> ReLU"),
        )

    acts = [None] if relu is None else [relu, None]
    return [build(act, *order) for act in acts for order in token_orders(shape)]


SIGMOID = "aten.sigmoid.default"


def _one_row(a: np.ndarray) -> np.ndarray:
    """One factor a channel, whatever its axis: ``[1, C]``."""
    return a.reshape(1, -1)


def _scaled(graph: Graph, mul: Node, factor: str | None = None) -> tuple[str, str, View] | None:
    """``(x, s, view)`` when ``mul`` is ``x`` with each channel times its own
    element of ``s`` (``factor``, if given): ``view`` is ``x`` as ``[.., C]``
    rows, ``C`` the last axis, or axis 1 of ``[1, C, H, W]``."""
    a = mul.arguments()
    for x, s in ((a["self"], a["other"]), (a["other"], a["self"])):
        if not isinstance(x, str) or not isinstance(s, str) or factor not in (None, s):
            continue
        xs, ss = shape_of(graph, x), shape_of(graph, s)
        aligned = (1,) * (len(xs) - len(ss)) + ss
        if len(xs) < 2 or len(ss) > len(xs):
            continue
        if aligned == (*(1,) * (len(xs) - 1), xs[-1]):
            return x, s, rows
        if len(xs) == 4 and xs[0] == 1 and aligned == (1, xs[1], 1, 1):
            return x, s, pixels
    return None


def _by_number(graph: Graph, mul: Node) -> list[Match]:
    """``x c``, ``c`` a number: every channel's factor (none for another product)."""
    a = mul.arguments()
    for x, c in ((a["self"], a["other"]), (a["other"], a["self"])):
        factor = number(graph, c)
        if (
            factor is None
            or not isinstance(x, str)
            or shape_of(graph, x) != shape_of(graph, mul.out)
        ):
            continue
        return [
            Match(
                "channel_scale_rows",
                {"rows": tokens, "features": features, "gate": 0},
                (mul.name,),
                (Binding("x", x, view), const("s", np.full((1, features), factor))),
                (Binding("out", mul.out, view),),
                f"times {factor:g}, {features} x{tokens}",
            )
            for view, tokens, features in token_orders(shape_of(graph, x))
        ]
    return []


@pattern(
    "channel_scale_rows",
    [SIGMOID, "aten.mul.Tensor"],
    reads={SIGMOID: ("self",), **MUL_READS},
)
def channel_scale(graph: Graph, node: Node) -> list[Match] | Reject:
    """``x * s`` or ``x * sigmoid(s)``, one ``s`` a channel, or one number."""
    gated = node.op == SIGMOID
    if not gated and (uniform := _by_number(graph, node)):
        return uniform
    mul = sole(graph, node.out, "aten.mul.Tensor") if gated else node
    if mul is None:
        return Reject("sigmoid not read by one product (a gate)")
    found = _scaled(graph, mul, node.out if gated else None)
    if found is None:
        return Reject("not a product with one factor a channel")
    x, factor, view = found
    s = node.arguments()["self"] if gated else factor
    features = math.prod(shape_of(graph, s))
    count = math.prod(shape_of(graph, x)) // features
    return [
        Match(
            "channel_scale_rows",
            {"rows": count, "features": features, "gate": int(gated)},
            (node.name, mul.name) if gated else (node.name,),
            (Binding("x", x, view), Binding("s", s, _one_row)),
            (Binding("out", mul.out, view),),
            f"{'gate' if gated else 'scale'} {features} channels x{count}",
        )
    ]


MUL = "aten.mul.Tensor"
#: The kernel's gates but none: ``affine_act_rows``' codes, less ReLU6, exp2 and exp.
_GATES = {op: reads for op, reads in ACT_READS.items() if op not in ("aten.exp.default",
          "aten.hardtanh.default")}  # fmt: skip


@pattern("swiglu_gate", [MUL, *_GATES], reads={**MUL_READS, **_GATES})
def gated_product(graph: Graph, node: Node) -> list[Match] | Reject:
    """``act(g) * u``, ``[..., F]`` each (SwiGLU's SiLU, GEGLU, Mish spelled
    out), or the product of two tensors: token-major and channel-major."""
    if node.op == MUL:
        a = node.arguments()
        g, u, mul, code = a["self"], a["other"], node, 0
    else:
        found, g = sole(graph, node.out, MUL), node.arguments()["self"]
        gate = code_of(node)
        if found is None or gate is None:
            return Reject("no activation of the kernel's, read by one product (act(g) * u)")
        m = found.arguments()
        u = m["other"] if m["self"] == node.out else m["self"]
        mul, code = found, gate
    shape = shape_of(graph, mul.out)
    if not all(isinstance(t, str) and _whole(graph, t, shape) for t in (g, u)):
        return Reject("not a product of two same-shape tensors")
    if len(shape) < 2:
        return Reject(f"a product of {list(shape)} (the kernel: [..., F])")
    tokens, features = math.prod(shape[:-1]), shape[-1]
    label = f"{node.op.split('.')[1]}(g) u" if code else "g u"

    def build(view: View, channels: int, lanes: int, order: str) -> Match:
        params: dict[str, object] = {"channels": channels, "tokens": lanes, "gate": code}
        return Match(
            "swiglu_gate",
            params,
            (node.name, mul.name) if code else (mul.name,),
            (Binding("g", g, _broadcast(view, shape)), Binding("u", u, _broadcast(view, shape))),
            (Binding("y", mul.out, view),),
            f"{label} {features} x{tokens} {order}",
        )

    return [build(rows, tokens, features, "rows"), build(columns, features, tokens, "^T")]
