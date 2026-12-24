"""Attention: the IPU's three attention ops (:mod:`ipu_compiler.ops`, made
from ``scaled_dot_product_attention`` by :mod:`ipu_compiler.rewrite`), each
one program: ``attn_scores_hd`` -> ``attn_softmax_tm`` -> ``attn_v_hd``.

The heads are numbered through the batches (``[B, H, L, D]`` is ``B H`` heads;
query head ``b H + h`` reads KV head ``b KV + h // group``, as grouped-query
attention does). K and V are channel-major (``[B kv_heads D, Lk]``, as
``linear_tm``'s ``cm_out`` writes them, a batch at a time). Q and O are
token-major, heads at stride D; with a batch, two candidates store them:
folded (``[Lq, B H D]``: the batches' heads side by side) and stacked (``[B
Lq, H D]``: the batches one under another, the kernels' ``batch``), which is
what ``linear_tm`` writes and reads of ``[B, L, C]``: layout picks. The scores
and the softmax's numerators are pair-interleaved rows, keys in the lanes;
``rv`` (1 / the sum) is a row of 128 queries.
"""

from __future__ import annotations

import math

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.ops import causal_bias
from ipu_compiler.patterns.core import Binding, Match, Reject, View, const, pattern, shape_of
from ipu_isa.geometry import LANES

LOG2E = math.log2(math.e)


def token_major(width: int | None = None, batch: int = 1) -> View:
    """``[..., H, L, D]`` -> ``[batch L, heads D]``: ``batch`` equal groups of
    the heads one under another, each its heads side by side; zero-padded to
    ``width`` columns."""

    def view(a: np.ndarray) -> np.ndarray:
        lq, d = a.shape[-2:]
        out = a.reshape(batch, -1, lq, d).transpose(0, 2, 1, 3).reshape(batch * lq, -1)
        return out if width is None else np.pad(out, ((0, 0), (0, width - out.shape[1])))

    return view


def channel_major(a: np.ndarray) -> np.ndarray:
    """``[..., KV, L, D]`` -> ``[kv_heads D, L]``."""
    lk, d = a.shape[-2:]
    return a.reshape(-1, lk, d).transpose(0, 2, 1).reshape(-1, lk)


def _pairs(a: np.ndarray) -> np.ndarray:
    """``[..., L, Lk]`` -> pair-interleaved rows: row ``((h np + p) T + kt) 2 + m``
    holds query ``2 p + m``'s keys ``128 kt ..``; zero past ``Lq`` and ``Lk``."""
    lq, lk = a.shape[-2:]
    pairs, tiles = -(-lq // 2), -(-lk // LANES)
    x = a.reshape(-1, lq, lk)
    padded = np.pad(x, ((0, 0), (0, 2 * pairs - lq), (0, LANES * tiles - lk)))
    return padded.reshape(-1, pairs, 2, tiles, LANES).transpose(0, 1, 3, 2, 4).reshape(-1, LANES)


def _query_rows(a: np.ndarray) -> np.ndarray:
    """``[..., L]`` -> rows of 128 queries a head: row ``h nbh + i // 128``."""
    lq = a.shape[-1]
    x = a.reshape(-1, lq)
    return np.pad(x, ((0, 0), (0, LANES * -(-lq // LANES) - lq))).reshape(-1, LANES)


def _heads(shape: tuple[int, ...]) -> int:
    return math.prod(shape[:-2])


#: The ops that number the same elements by other axes.
_VIEWS = ("aten.view.default", "aten._unsafe_view.default", "aten.reshape.default")


def _stackings(graph: Graph, value: str, kv_heads: int) -> list[int]:
    """The ``batch`` of each candidate for ``value``, ``[..., H, L, D]``: 1 (the
    batches folded into the heads), and the batch where there is one (stacked):
    its own, or that of a view it comes from or goes to (a ``bmm`` numbers
    windows and heads as one axis)."""
    shape, made = shape_of(graph, value), graph.producer(value)
    around = [u.out for u in graph.users(value) if u.op in _VIEWS]
    around += [str(made.args[0])] if made is not None and made.op in _VIEWS else []
    shapes = [shape, *(s for v in around if (s := shape_of(graph, v))[-2:] == shape[-2:])]
    batches = dict.fromkeys((1, *(math.prod(s[:-3]) for s in shapes)))
    return [b for b in batches if kv_heads % b == 0]


def _shape_params(batch: int, heads: int, kv_heads: int) -> dict[str, int]:
    """The kernels' head counts (a batch's) for ``heads`` in ``batch`` groups."""
    counts = {"heads": heads // batch, "kv_heads": kv_heads // batch}
    return counts if batch == 1 else {"batch": batch, **counts}


@pattern(
    "attn_scores_hd",
    ["ipu.attn_scores.default"],
    reads={"ipu.attn_scores.default": ("q", "k", "causal", "bias")},
)
def attn_scores(graph: Graph, node: Node) -> list[Match] | Reject:
    """``q k^T`` per head (+ the causal mask's bias, or a mask's given one)."""
    a = node.arguments()
    q, k, causal, bias = a["q"], a["k"], a["causal"], a["bias"]
    qs, ks = shape_of(graph, q), shape_of(graph, k)
    if len(qs) < 3 or qs[:-3] != ks[:-3]:
        return Reject(f"q {list(qs)}, k {list(ks)} (attn_scores_hd takes [..., H, L, D])")
    heads, kv, (lq, d), lk = _heads(qs), _heads(ks), qs[-2:], ks[-2]
    if causal and bias is not None:
        return Reject("a causal mask and a given one (the kernel adds one bias)")
    masked = causal or bias is not None
    label = f"Attention scores {heads}/{kv} heads x {d}, {lq}x{lk}"
    label += " causal" if causal else " masked" if masked else ""
    mask: tuple[Binding, ...] = ()
    if causal:
        mask = (const("m", causal_bias(lq, lk).numpy()),)
    elif bias is not None:
        mask = (Binding("m", bias, lambda m: m.reshape(lq, lk)),)

    def build(batch: int) -> Match:
        width = LANES * -(-heads // batch * d // LANES)
        inputs = (Binding("q", q, token_major(width, batch)), Binding("k", k, channel_major), *mask)
        params = {**_shape_params(batch, heads, kv), "head_dim": d, "lq": lq, "lk": lk}
        return Match("attn_scores_hd", {**params, "masked": masked}, (node.name,), inputs,
                     (Binding("s", node.out, _pairs),), label)  # fmt: skip

    return [build(batch) for batch in _stackings(graph, q, kv)]


@pattern(
    "attn_softmax_tm",
    ["ipu.attn_softmax.default"],
    reads={"ipu.attn_softmax.default": ("s", "scale")},
)
def attn_softmax(graph: Graph, node: Node) -> list[Match] | Reject:
    """``e = exp(scale (s - max))`` and ``rv = 1 / sum(e)``: both results."""
    if node.item != 0:
        return Reject("attn_softmax_tm is anchored at the numerators (result 0)")
    a = node.arguments()
    s = a["s"]
    rv = next((u for u in graph.users(s) if u.op == node.op and u.item == 1), None)
    if rv is None:
        return Reject("the softmax's 1 / sum is not read")
    shape = shape_of(graph, s)
    lq, lk = shape[-2:]
    exp2_scale = float(np.float32(a["scale"] * LOG2E))
    params = {"heads": _heads(shape), "lq": lq, "lk": lk, "exp2_scale": exp2_scale}
    outputs = (Binding("e", node.out, _pairs), Binding("rv", rv.out, _query_rows))
    return [Match("attn_softmax_tm", params, (node.name, rv.name), (Binding("s", s, _pairs),),
                  outputs, f"Attention softmax {params['heads']} heads, {lq}x{lk}")]  # fmt: skip


@pattern(
    "attn_v_hd",
    ["ipu.attn_v.default"],
    reads={"ipu.attn_v.default": ("e", "rv", "v")},
)
def attn_v(graph: Graph, node: Node) -> list[Match] | Reject:
    """``(e @ v) * rv`` per head, token-major (folded or stacked batches)."""
    a = node.arguments()
    e, rv, v = a["e"], a["rv"], a["v"]
    es, vs = shape_of(graph, e), shape_of(graph, v)
    if len(es) < 3 or es[:-3] != vs[:-3]:  # batch folds into heads: one batch each
        return Reject(f"P {list(es)}, v {list(vs)} (attn_v_hd takes [..., H, L, D])")
    heads, kv, (lq, lk), d = _heads(es), _heads(vs), es[-2:], vs[-1]
    inputs = (
        Binding("e", e, _pairs),
        Binding("rv", rv, _query_rows),
        Binding("v", v, channel_major),
    )
    label = f"Attention P.V {heads}/{kv} heads x {d}, {lq}x{lk}"

    def build(batch: int) -> Match:
        params = {**_shape_params(batch, heads, kv), "head_dim": d, "lq": lq, "lk": lk}
        return Match("attn_v_hd", params, (node.name,), inputs,
                     (Binding("o", node.out, token_major(batch=batch)),), label)  # fmt: skip

    return [build(batch) for batch in _stackings(graph, node.out, kv)]
