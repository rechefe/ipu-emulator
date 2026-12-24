"""Rotary position embedding, half-split (LLaMA's ``apply_rotary_pos_emb``):
``x * cos + rotate_half(x) * sin``, ``rotate_half(x) = cat(-x[..., h:], x[..., :h])``,
seven ATen ops on ``x [..., H, L, D]`` and the tables ``cos``, ``sin``
(``[..., L, D]``, the same for every head).

Two kernels, two layouts: ``rope_tm`` rotates token-major rows (Q, as
attention reads it), ``rope`` channel-major ones (K: attention's K^T). The
layout pass picks the one the reader takes. ``rope_tm`` takes each lane's
cos and sin (a head's ``D`` lanes repeated across the row; at ``D`` 256 one
value a pair); ``rope`` one value a pair (``[D / 2, L]``). One value a pair
is offered only when the tables' halves are equal by construction: the
angles are ``cat([f, f], -1)`` (as LLaMA's rotary embedding builds them),
through element-wise ops only, or a constant whose halves are equal, or rows
of one picked at a run-time position.
"""

from __future__ import annotations

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.attention import channel_major, token_major
from ipu_compiler.patterns.core import (
    ADD_READS,
    MUL_READS,
    Binding,
    Match,
    Reject,
    pattern,
    shape_of,
    sole,
)
from ipu_isa.geometry import LANES

ADD, MUL, CAT, NEG = "aten.add.Tensor", "aten.mul.Tensor", "aten.cat.default", "aten.neg.default"
SLICE = "aten.slice.Tensor"
_END = 2**63 - 1

#: Element-wise ops a table may pass through and keep its halves equal.
_SAME_PER_ELEMENT = frozenset({"aten.cos.default", "aten.sin.default", "aten._to_copy.default"})
#: Ops that pick rows of a ``[positions, D]`` table.
_PICKS_ROWS = frozenset(
    {"aten.index.Tensor", "aten.index_select.default", "aten.embedding.default"}
)
_KEEP_LAST = frozenset({"aten.unsqueeze.default", "aten.mul.Tensor", "aten.mul.Scalar"})


def _operands(node: Node) -> tuple[object, object]:
    a = node.arguments()
    return a["self"], a["other"]


def _half(graph: Graph, value: str, x: str, start: int, stop: int) -> Node | None:
    """The slice of ``x`` reading ``value``'s features ``start:stop`` on the last axis."""
    node = graph.producer(value)
    if node is None or node.op != SLICE or sole(graph, value) is None:
        return None
    a = node.arguments()
    rank = len(shape_of(graph, x))
    if a["self"] != x or a["dim"] not in (-1, rank - 1) or a["step"] != 1:
        return None
    end = min(a["end"] if a["end"] is not None else _END, shape_of(graph, x)[-1])
    return node if (a["start"] or 0, end) == (start, stop) else None


def _rotated(graph: Graph, value: str) -> tuple[str, list[Node]] | None:
    """``x`` and the nodes of ``cat(-x[..., h:], x[..., :h], -1)`` = ``value``."""
    cat = graph.producer(value)
    if cat is None or cat.op != CAT or sole(graph, value) is None:
        return None
    a = cat.arguments()
    parts, dim = a["tensors"], a["dim"]
    if len(parts) != 2 or dim not in (-1, len(shape_of(graph, value)) - 1):
        return None
    neg = graph.producer(parts[0])
    if neg is None or neg.op != NEG or sole(graph, parts[0]) is None:
        return None
    upper = graph.producer(neg.arguments()["self"])
    if upper is None or upper.op != SLICE:
        return None
    x = upper.arguments()["self"]
    d = shape_of(graph, x)[-1]
    hi, lo = (
        _half(graph, neg.arguments()["self"], x, d // 2, d),
        _half(graph, parts[1], x, 0, d // 2),
    )
    if hi is None or lo is None or d % 2:
        return None
    return x, [cat, neg, hi, lo]


def _halves_equal(graph: Graph, value: str) -> bool:
    """Whether ``value``'s last-axis halves are equal by construction (see the
    module docstring)."""
    node = graph.producer(value)
    if node is None:
        data = graph.values[value].data
        if data is None:
            return False
        h = data.shape[-1] // 2
        return bool(np.array_equal(data[..., :h], data[..., h:]))
    if node.op == CAT:
        a = node.arguments()
        parts, dim = a["tensors"], a["dim"]
        rank = len(shape_of(graph, value))
        return len(parts) == 2 and parts[0] == parts[1] and dim in (-1, rank - 1)
    if node.op in _PICKS_ROWS:  # the rows of the call's positions
        a = node.arguments()
        embedding = node.op == "aten.embedding.default"
        table = a["weight"] if embedding else a["self"]
        rows_only = embedding or (
            a["dim"] == 0 if node.op == "aten.index_select.default" else len(a["indices"]) == 1
        )
        return rows_only and len(shape_of(graph, table)) == 2 and _halves_equal(graph, table)
    if node.op in _SAME_PER_ELEMENT:
        return _halves_equal(graph, node.args[0])
    if node.op in _KEEP_LAST:
        a = node.arguments()
        if node.op == "aten.unsqueeze.default":
            last = a["dim"] in (-1, len(shape_of(graph, value)) - 1)
            return not last and _halves_equal(graph, a["self"])
        others = [v for v in (a["self"], a["other"]) if isinstance(v, str)]
        return len(others) == 1 and _halves_equal(graph, others[0])
    return False


ROPE_READS = {
    **ADD_READS,
    **MUL_READS,
    CAT: ("tensors", "dim"),
    NEG: ("self",),
    SLICE: ("self", "dim", "start", "end", "step"),
}


def _match(graph: Graph, node: Node) -> tuple[str, str, str, list[Node]] | Reject:
    """``(x, cos, sin, covered)`` of ``x * cos + rotate_half(x) * sin`` at its add."""
    made = [graph.producer(v) if isinstance(v, str) else None for v in _operands(node)]
    products = [p for p in made if p is not None and p.op == MUL and sole(graph, p.out) is not None]
    if len(products) != len(made):
        return Reject("not the sum of two products (RoPE's x cos + rotate_half(x) sin)")
    for direct, rotated in (products, products[::-1]):
        for r, sin in (_operands(rotated), _operands(rotated)[::-1]):
            found = _rotated(graph, r) if isinstance(r, str) else None
            if found is None:
                continue
            x, nodes = found
            a, b = _operands(direct)
            cos = b if a == x else a if b == x else None
            if isinstance(cos, str) and isinstance(sin, str):
                return x, cos, sin, [node, direct, rotated, *nodes]
    return Reject("no rotate_half(x) * sin beside x * cos")


def _tables(graph: Graph, x: str, cos: str, sin: str) -> str | None:
    """Why the tables are no per-position ``[L, D]`` shared by the heads, if they are not."""
    *_, length, d = shape_of(graph, x)
    for t in (cos, sin):
        shape = shape_of(graph, t)
        if shape[-2:] != (length, d) or int(np.prod(shape)) != length * d:
            return f"table {list(shape)} (RoPE's: [L, D] = [{length}, {d}], shared by the heads)"
    return None


def _lanes(a: np.ndarray) -> np.ndarray:
    """A ``[..., L, D]`` table as ``[L, 128]``: each lane's value, the heads
    side by side (``D`` <= 128); at ``D`` 256, lane ``i`` is pair ``i``'s (the
    halves equal)."""
    length, d = a.shape[-2:]
    t = a.reshape(length, d)
    return np.tile(t, (1, LANES // d)) if d <= LANES else t[:, :LANES]


def _pairs_cm(a: np.ndarray) -> np.ndarray:
    """A ``[..., L, D]`` table as ``[D / 2, L]``: one value a pair."""
    length, d = a.shape[-2:]
    return a.reshape(length, d)[:, : d // 2].T


@pattern("rope_tm", [ADD], reads=ROPE_READS, priority=5)
def rope_tm(graph: Graph, node: Node) -> list[Match] | Reject:
    """Token-major RoPE (Q: heads at stride D in a token's row)."""
    found = _match(graph, node)
    if isinstance(found, Reject):
        return found
    x, cos, sin, covered = found
    why = _tables(graph, x, cos, sin)
    if why is not None:
        return Reject(why)
    shape = shape_of(graph, x)
    d, width = shape[-1], int(np.prod(shape[:-2])) * shape[-1]
    if d > LANES and not (_halves_equal(graph, cos) and _halves_equal(graph, sin)):
        return Reject(f"head_dim {d} with unequal table halves (rope_tm: one angle a pair)")
    params = {"tokens": shape[-2], "width": width, "features": width, "head_dim": d}
    inputs = (Binding("x", x, token_major()), Binding("cos", cos, _lanes),
              Binding("sin", sin, _lanes))  # fmt: skip
    out = Binding("y", node.out, token_major(LANES * -(-width // LANES)))
    return [Match("rope_tm", params, tuple(n.name for n in covered), inputs, (out,),
                  f"RoPE {width // d} heads x {d}, {shape[-2]} tokens")]  # fmt: skip


@pattern("rope", [ADD], reads=ROPE_READS, priority=5)
def rope(graph: Graph, node: Node) -> list[Match] | Reject:
    """Channel-major RoPE (K: a channel a row, the positions in the lanes)."""
    found = _match(graph, node)
    if isinstance(found, Reject):
        return found
    x, cos, sin, covered = found
    why = _tables(graph, x, cos, sin)
    if why is not None:
        return Reject(why)
    if not (_halves_equal(graph, cos) and _halves_equal(graph, sin)):
        return Reject("the tables' halves are not equal by construction (rope: one angle a pair)")
    shape = shape_of(graph, x)
    d = shape[-1]
    params = {"heads": int(np.prod(shape[:-2])), "head_dim": d, "tokens": shape[-2]}
    inputs = (Binding("x", x, channel_major), Binding("cos", cos, _pairs_cm),
              Binding("sin", sin, _pairs_cm))  # fmt: skip
    return [Match("rope", params, tuple(n.name for n in covered), inputs,
                  (Binding("y", node.out, channel_major),),
                  f"RoPE {params['heads']} heads x {d}, {shape[-2]} tokens ^T")]  # fmt: skip
