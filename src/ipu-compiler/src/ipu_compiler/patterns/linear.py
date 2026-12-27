"""The token-major Linear (``gemm_tm``): any ``[..., F]`` input, its leading
axes the tokens; the bias, a residual add after it and an activation fused.
Its cache append (:func:`cache_append`): new keys or values written into the
rows of a cache that stays in XMEM."""

from __future__ import annotations

import math

import numpy as np
import torch

from ipu_compiler import storage
from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.core import (
    ADD_READS,
    Binding,
    Match,
    Reject,
    View,
    const,
    epilogues,
    pattern,
    rows,
    shape_of,
    sole,
)
from ipu_compiler.positions import CACHE_WRITE, Position, PositionError

#: ``linear_tm``'s ``act_out`` codes (its own table: not GroupNorm's).
ACT_OUT = {
    "aten.silu.default": 1,
    "aten.relu.default": 3,
    "aten.tanh.default": 7,
}
_NAMES = {1: "SiLU", 2: "GELU(tanh)", 3: "ReLU", 4: "GELU", 5: "ReLU6", 6: "ELU", 7: "Tanh"}


#: What ``linear_tm`` reads of the activations it fuses (:func:`act_out_code`).
ACT_OUT_READS: dict[str, tuple[str, ...]] = {
    **{op: ("self",) for op in ACT_OUT},
    "aten.gelu.default": ("self", "approximate"),
    "aten.hardtanh.default": ("self", "min_val", "max_val"),
    "aten.elu.default": ("self", "alpha", "scale", "input_scale"),
}


def act_out_code(node: Node) -> int | None:
    """``node``'s ``act_out`` code, if ``linear_tm`` fuses it."""
    a = node.arguments() if node.op in ACT_OUT_READS else {}
    if node.op == "aten.gelu.default":
        return {"tanh": 2, "none": 4}.get(a["approximate"])
    if node.op == "aten.hardtanh.default":
        return 5 if (a["min_val"], a["max_val"]) == (0, 6) else None
    if node.op == "aten.elu.default":
        return 6 if (a["alpha"], a["scale"], a["input_scale"]) == (1, 1, 1) else None
    return ACT_OUT.get(node.op)


def residual_of(graph: Graph, value: str) -> tuple[Node, str] | None:
    """The add reading ``value`` (its sole reader) and its other operand, of
    the same shape: a residual a kernel seeds its accumulator with."""
    add = sole(graph, value, "aten.add.Tensor")  # alpha: the contract's (ADD_READS)
    if add is None:
        return None
    other = next((a for a in add.args if a != value), None)
    if not isinstance(other, str) or shape_of(graph, other) != shape_of(graph, value):
        return None
    return add, other


#: The most tokens of one of ``gemm_tm``'s batches: more go in several.
CALL_TOKENS = 4096


def _batches(tokens: int) -> int:
    """The fewest equal batches of at most :data:`CALL_TOKENS` tokens."""
    return next(n for n in range(1, tokens + 1) if tokens % n == 0 and tokens // n <= CALL_TOKENS)


def _swapped(view: View) -> View:
    """``view`` of ``[A, B, F]`` read as ``[B, A, F]``."""
    return lambda a: view(a.swapaxes(0, 1))


#: A Linear's arguments.
LINEAR_READS = {"aten.linear.default": ("input", "weight", "bias")}


@pattern("linear_tm", ["aten.linear.default"], reads={**LINEAR_READS, **ADD_READS, **ACT_OUT_READS})
def linear_tm(graph: Graph, node: Node) -> list[Match] | Reject:
    """``act(r + x @ W^T + b)``, every leading axis of ``x`` a token. The
    tokens' order is free: for ``[A, B, F]``, either axis is the outer one
    (time before batch, as ``nn.MultiheadAttention`` hands its Linears)."""
    a = node.arguments()
    x, w, b = a["input"], a["weight"], a["bias"]
    xs, ws = shape_of(graph, x), shape_of(graph, w)
    if len(xs) < 2:
        return Reject(f"input {list(xs)} (linear_tm takes [..., F])")
    tokens = math.prod(xs[:-1])
    residual = residual_of(graph, node.out)

    def build(res: tuple[Node, str] | None, act: Node | None, view: View) -> Match:
        covered, last = [node.name], node.out
        inputs = [Binding("x", x, view), Binding("w", w)]
        if b is not None:
            inputs.append(Binding("b", b))
        if res is not None:
            covered.append(res[0].name)
            last = res[0].out
            inputs.append(Binding("r", res[1], view))
        code = 0
        if act is not None:
            code = act_out_code(act) or 0
            covered.append(act.name)
            last = act.out
        batch = _batches(tokens)
        params = {"tokens": tokens // batch, "in_features": ws[1], "out_features": ws[0],
                  "has_bias": b is not None, "has_residual": res is not None, "act_out": code}  # fmt: skip
        if batch > 1:
            params["batch"] = batch
        label = f"Linear {ws[1]}->{ws[0]} x{tokens}"
        label += " +residual" if res is not None else ""
        label += f" -> {_NAMES[code]}" if code else ""
        return Match("linear_tm", params, tuple(covered), tuple(inputs),
                     (Binding("y", last, view),), label)  # fmt: skip

    orders: list[View] = [rows]
    if len(xs) == 3 and min(xs[:2]) > 1:
        orders.append(_swapped(rows))
    after = node.out if residual is None else residual[0].out
    act = sole(graph, after)
    act = act if act is not None and act_out_code(act) is not None else None
    built = [build(r, a, view) for r, a in epilogues(residual, act) for view in orders]
    return [*built, *_channel_major(graph, node)]


def _channel_major(graph: Graph, node: Node) -> list[Match]:
    """The bare Linear, ``y`` written channel-major (``yc``: attention's
    K^T / V^T): all the tokens along the lanes, or each batch's on rows of its
    own (``[B, L, F]``, or ``[L, B, F]`` read as it)."""
    a = node.arguments()
    x, w, b = a["input"], a["weight"], a["bias"]
    xs, ws = shape_of(graph, x), shape_of(graph, w)
    tokens = math.prod(xs[:-1])

    def build(batch: int, taken: View, written: View) -> Match:
        inputs = [Binding("x", x, taken), Binding("w", w)]
        if b is not None:
            inputs.append(Binding("b", b))
        params = {"tokens": tokens // batch, "in_features": ws[1], "out_features": ws[0],
                  "has_bias": b is not None, "cm_out": True}  # fmt: skip
        if batch > 1:
            params["batch"] = batch
        return Match("linear_tm", params, (node.name,), tuple(inputs),
                     (Binding("yc", node.out, written),), f"Linear {ws[1]}->{ws[0]} x{tokens} ^T")  # fmt: skip

    out = [build(n, rows, stacked_columns(n)) for n in dict.fromkeys((1, math.prod(xs[:-2])))]
    if len(xs) == 3 and min(xs[:2]) > 1:
        out.append(build(xs[1], _swapped(rows), _swapped(stacked_columns(xs[1]))))
    return out


#: The index-only ops a cache append may cover between a projection and the
#: update, all their arguments read: they are replayed on element numbers.
VIEW_READS = {
    "aten.view.default": ("self", "size"),
    "aten.permute.default": ("self", "dims"),
    "aten.unsqueeze.default": ("self", "dim"),
    "aten.as_strided.default": ("self", "size", "stride", "storage_offset"),
}


@pattern(
    "linear_tm",
    [CACHE_WRITE],
    reads={CACHE_WRITE: ("cache", "new", "at", "dim"), **LINEAR_READS, **VIEW_READS},
)
def cache_append(graph: Graph, node: Node) -> list[Match] | Reject:
    """New keys or values written into a cache's own rows, every other place
    of the cache as it was (``cache_write``): the cache is channel-major, a
    channel a row and its places in the lanes, as attention reads K^T and V^T.

    The projection that makes them is the same step where it has no bias (the
    kernel's accumulator starts from the bias or from the cache's row, not from
    both) and nothing but index ops lies between; else (after RoPE, a bias, a
    norm, or for several batches) the values go through a Linear whose weight
    is the identity: ``1 x`` and zeros, exact."""
    a = node.arguments()
    cache, new, at, dim = str(a["cache"]), str(a["new"]), str(a["at"]), a["dim"]
    if graph.mutated.get(cache) != node.out:
        return Reject(f"{cache} is not a tensor the module writes in place, or not its last write")
    others = [u.name for u in graph.users(cache) if u.name != node.name]
    if others or graph.is_result(cache):
        by = others[0] if others else "the caller"
        return Reject(f"{cache} is read by {by} besides its update, which overwrites its rows")
    shape = shape_of(graph, cache)
    length, count = shape[dim], shape_of(graph, new)[dim]
    channels = math.prod(shape) // length
    position, first = Position(at, count, length), 0
    places = graph.values[at].data
    if places is not None:
        try:
            first = position.first(torch.from_numpy(places))
        except PositionError as error:
            return Reject(str(error))

    def by_place(values: np.ndarray) -> np.ndarray:  # [places, channels]
        return np.moveaxis(values, dim, -1).reshape(channels, -1).T

    def build(covered: list[Node], x: Binding, w: Binding, wide: int, label: str) -> Match:
        params = {"tokens": count, "in_features": wide, "out_features": channels,
                  "has_bias": False, "cm_out": True, "cache_write": True,
                  "cache_keys": length, "key_offset": first}  # fmt: skip
        written = Binding("yc", node.out, lambda c: by_place(c).T, over=cache)
        return Match("linear_tm", params, (node.name, *(n.name for n in covered)), (x, w),
                     (written,), f"{label}, {count} of {length} places",
                     {} if places is not None else {"key_offset": position})  # fmt: skip

    identity = build([], Binding("x", new, by_place), const("w", np.eye(channels)), channels,
                     f"Cache append {channels}")  # fmt: skip
    projection = _projection(graph, new, by_place)
    if projection is None:
        return [identity]
    linear, between = projection
    x, w = str(linear.arguments()["input"]), str(linear.arguments()["weight"])
    wide = shape_of(graph, w)[1]
    fused = build([linear, *between], Binding("x", x, rows), Binding("w", w), wide,
                  f"Linear {wide}->{channels} into a cache")  # fmt: skip
    return [fused, identity]


def _projection(graph: Graph, new: str, by_place: View) -> tuple[Node, list[Node]] | None:
    """The Linear without a bias that makes ``new``, a token a place, and the
    index ops between, each read by the next alone."""
    path: list[Node] = []
    value = new
    while (made := graph.producer(value)) is not None and sole(graph, value) is not None:
        if made.op == "aten.linear.default":
            if made.arguments()["bias"] is not None:
                return None
            ids = storage.index(shape_of(graph, made.out))
            placed = storage.elements(graph, path).reshape(shape_of(graph, new)) if path else ids
            return (made, path) if np.array_equal(by_place(placed), rows(ids)) else None
        if made.op not in VIEW_READS:
            return None
        path.insert(0, made)
        value = str(made.args[0])
    return None


def columns(a: np.ndarray) -> np.ndarray:
    """``[..., F]`` -> ``[F, tokens]``: a feature a row."""
    return rows(a).T


def stacked_columns(batch: int) -> View:
    """``[..., F]`` -> ``[batch F, tokens / batch]``: :func:`columns` of each
    of ``batch`` groups of the tokens, one under another."""

    def view(a: np.ndarray) -> np.ndarray:
        groups = a.reshape(batch, -1, a.shape[-1])
        return groups.transpose(0, 2, 1).reshape(batch * a.shape[-1], -1)

    return view
