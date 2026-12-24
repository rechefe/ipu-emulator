"""Row-wise normalisations of ``[..., F]`` tensors, every leading axis a row:
LayerNorm (with its activation), RMSNorm (as LlamaRMSNorm writes it) and
softmax over the last axis."""

from __future__ import annotations

import math

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.core import (
    ACT,
    ACT_NAMES,
    ACT_READS,
    ADD_READS,
    MUL_READS,
    Binding,
    Match,
    Reject,
    View,
    const,
    following_act,
    pattern,
    rows,
    shape_of,
    sole,
)

LAYER_NORM = "aten.layer_norm.default"
_LN_READS = ("input", "normalized_shape", "weight", "bias", "eps")


@pattern(
    "layernorm_rows",
    [LAYER_NORM],
    reads={LAYER_NORM: (*_LN_READS, "cudnn_enable"), **ACT_READS},  # cudnn: a backend hint
)
def layer_norm(graph: Graph, node: Node) -> list[Match] | Reject:
    """``act(LayerNorm(x))`` over the last axis (``act``: GroupNorm's codes)."""
    a = node.arguments()
    x, normalized, gamma, beta, eps = (
        a["input"], a["normalized_shape"], a["weight"], a["bias"], a["eps"]
    )  # fmt: skip
    shape = shape_of(graph, x)
    if len(normalized) != 1:
        return Reject(f"normalised over {list(normalized)} (the kernel: the last axis only)")
    features = shape[-1]
    affine = (
        Binding("gamma", gamma) if gamma is not None else const("gamma", np.ones(features)),
        Binding("beta", beta) if beta is not None else const("beta", np.zeros(features)),
    )
    act = following_act(graph, node.out, ACT.values())

    def build(act: Node | None, view: View) -> Match:
        code = ACT[act.op] if act is not None else 0
        covered = (node.name, act.name) if act is not None else (node.name,)
        last = act.out if act is not None else node.out
        params = {"batch": math.prod(shape[:-1]), "features": features,
                  "eps": float(np.float32(eps)), "act": code}  # fmt: skip
        return Match(
            "layernorm_rows",
            params,
            covered,
            (Binding("x", x, view), *affine),
            (Binding("y", last, view),),
            f"LayerNorm {features} x{params['batch']}" + (f" +{ACT_NAMES[code]}" if code else ""),
        )

    acts = [act, None] if act is not None else [None]
    return [build(act, view) for act in acts for view in _orders(shape)]


def _orders(shape: tuple[int, ...]) -> list[View]:
    """The orders the rows of ``[..., F]`` may be stored in: the leading axes',
    and of heads (``[B, H, L, F]``) a token's one after another, as a Linear
    writes them."""
    if len(shape) != 4 or min(shape[1:3]) == 1:
        return [rows]
    return [rows, lambda a: rows(a.swapaxes(1, 2))]


POW, MEAN, RSQRT = "aten.pow.Tensor_Scalar", "aten.mean.dim", "aten.rsqrt.default"
ADD, MUL = "aten.add.Tensor", "aten.mul.Tensor"


def _other(node: Node, value: str) -> object:
    """The operand of a binary ``node`` that is not ``value``."""
    a = node.arguments()
    return a["other"] if a["self"] == value else a["self"] if a["other"] == value else None


@pattern(
    "rmsnorm_rows",
    [POW],
    reads={
        POW: ("self", "exponent"),
        MEAN: ("self", "dim", "keepdim"),
        RSQRT: ("self",),
        **ADD_READS,
        **MUL_READS,
    },  # fmt: skip
)
def rms_norm(graph: Graph, node: Node) -> list[Match] | Reject:
    """``x * rsqrt(mean(x^2, -1) + eps) [* w]``, LlamaRMSNorm's six ops."""
    a = node.arguments()
    x = a["self"]
    shape = shape_of(graph, x)
    mean = sole(graph, node.out, MEAN)
    if a["exponent"] != 2 or mean is None:
        return Reject("not x^2 read by a mean (an RMSNorm's sum of squares)")
    m = mean.arguments()
    add = sole(graph, mean.out, ADD)
    eps = _other(add, mean.out) if add is not None else None
    if list(m["dim"]) not in ([-1], [len(shape) - 1]) or not m["keepdim"]:
        return Reject(f"mean over {m['dim']} (RMSNorm's: the last axis, kept)")
    if add is None or not isinstance(eps, int | float):
        return Reject("the mean of squares plus no constant eps")
    rsqrt = sole(graph, add.out, RSQRT)
    scale = sole(graph, rsqrt.out, MUL) if rsqrt is not None else None
    if rsqrt is None or scale is None or _other(scale, rsqrt.out) != x:
        return Reject("rsqrt(mean(x^2) + eps) does not scale x")
    features = shape[-1]
    w: str | None = None
    weighted = sole(graph, scale.out, MUL)
    if weighted is not None:
        other = _other(weighted, scale.out)
        if isinstance(other, str) and graph.values[other].kind in ("param", "const"):
            w = other if shape_of(graph, other) == (features,) else None

    def build(weight: bool, view: View) -> Match:
        covered = [node.name, mean.name, add.name, rsqrt.name, scale.name]
        inputs = [Binding("x", x, view)]
        last = scale.out
        if weight:
            assert weighted is not None  # ``w`` is its operand
            covered.append(weighted.name)
            inputs.append(Binding("w", w))
            last = weighted.out
        params = {"tokens": math.prod(shape[:-1]), "features": features,
                  "eps": float(np.float32(eps)), "weight": weight}  # fmt: skip
        label = f"RMSNorm {features} x{params['tokens']}" + (" *w" if weight else "")
        return Match("rmsnorm_rows", params, tuple(covered), tuple(inputs),
                     (Binding("y", last, view),), label)  # fmt: skip

    weights = [True, False] if w is not None else [False]
    return [build(weight, view) for weight in weights for view in _orders(shape)]


SOFTMAX = "aten._softmax.default"


@pattern("softmax", [SOFTMAX], reads={SOFTMAX: ("self", "dim", "half_to_float")})
def softmax(graph: Graph, node: Node) -> list[Match] | Reject:
    """``softmax(x, dim=-1)``, every leading axis a row (the routed kernel by
    row length: one chunk, part of one, or several)."""
    a = node.arguments()
    x, dim = a["self"], a["dim"]
    if a["half_to_float"]:
        return Reject("softmax of half to float (the kernels: one format in and out)")
    shape = shape_of(graph, x)
    if dim not in (-1, len(shape) - 1):
        return Reject(f"softmax over axis {dim} of {list(shape)} (the row kernels: the last)")
    n = shape[-1]
    return [
        Match(
            "softmax",
            {"rows": math.prod(shape[:-1]), "n": n, "dim": 1},
            (node.name,),
            (Binding("x", x, rows),),
            (Binding("y", node.out, rows),),
            f"Softmax {n} x{math.prod(shape[:-1])}",
        )
    ]
