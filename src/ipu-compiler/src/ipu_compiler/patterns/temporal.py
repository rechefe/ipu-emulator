"""Patterns of the time-major 1-d kernels (DP3's U-Net): Conv1d and its
transpose, GroupNorm with its activation and FiLM, a Linear with activations
before and after."""

from __future__ import annotations

import math

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.core import (
    ACT,
    ACT_NAMES,
    ACT_READS,
    ADD_READS,
    INPUT_ACTS,
    MUL_READS,
    Binding,
    Match,
    Reject,
    const,
    flat,
    following_act,
    pattern,
    pixels,
    producer_act,
    shape_of,
    sole,
    time_major,
)

CONVOLUTION = "aten.convolution.default"
GROUP_NORM = "aten.group_norm.default"
LINEAR = "aten.linear.default"

_CONV_READS = ("input", "weight", "bias", "stride", "padding", "dilation", "transposed",
               "output_padding", "groups")  # fmt: skip


@pattern(
    "conv1d",
    [CONVOLUTION],
    reads={CONVOLUTION: _CONV_READS},
    priority=0,
    emits=("conv_transpose1d",),
)
def _conv(graph: Graph, node: Node) -> list[Match] | Reject:
    """A 1-d convolution (or transposed), batch 1, groups 1, dilation 1."""
    a = node.arguments()
    x, w, b, stride, padding = a["input"], a["weight"], a["bias"], a["stride"], a["padding"]
    dilation, transposed, out_pad, groups = (
        a["dilation"], a["transposed"], a["output_padding"], a["groups"]
    )  # fmt: skip
    xs, ws = shape_of(graph, x), shape_of(graph, w)
    if len(xs) != 3:
        return Reject(f"{len(xs) - 2}-d convolution (only 1-d has a pattern)")
    if xs[0] != 1:
        return Reject(f"batch {xs[0]} (the time-major kernels take batch 1)")
    if groups != 1 or any(d != 1 for d in dilation):
        return Reject(f"groups={groups} dilation={list(dilation)}")
    if any(p != 0 for p in out_pad):
        return Reject(f"output_padding={list(out_pad)}")
    if transposed:
        op, cin, cout = "conv_transpose1d", ws[0], ws[1]
    else:
        op, cin, cout = "conv1d", ws[1], ws[0]
    params = {"cin": cin, "cout": cout, "t_in": xs[2], "k": ws[2], "stride": stride[0],
              "pad": padding[0]}  # fmt: skip
    bias = Binding("b", b) if b is not None else const("b", np.zeros(cout))
    name = "ConvTranspose1d" if transposed else "Conv1d"
    return [
        Match(
            op,
            params,
            (node.name,),
            (Binding("x", x, time_major), Binding("w", w), bias),
            (Binding("y", node.out, time_major),),
            f"{name} {cin}->{cout} k{ws[2]} s{stride[0]} @T{xs[2]}",
        )
    ]


def _film(graph: Graph, value: str) -> tuple[Node, Node, str, str] | None:
    """``scale * value + bias`` with per-channel ``[1, C, 1..]`` scale and bias."""
    mul = sole(graph, value, "aten.mul.Tensor")  # add's alpha: the contract's (ADD_READS)
    if mul is None:
        return None
    scale = next((a for a in mul.args if a != value), None)
    add = sole(graph, mul.out, "aten.add.Tensor")
    if scale is None or add is None:
        return None
    bias = next((a for a in add.args[:2] if a != mul.out), None)
    _, channels, *rest = shape_of(graph, value)
    per_channel = (1, channels, *(1 for _ in rest))
    if bias is None or not isinstance(scale, str) or not isinstance(bias, str):
        return None
    if shape_of(graph, scale) != per_channel or shape_of(graph, bias) != per_channel:
        return None
    return mul, add, scale, bias


@pattern(
    "groupnorm_mish_tm",
    [GROUP_NORM],
    reads={GROUP_NORM: ("input", "num_groups", "weight", "bias", "eps", "cudnn_enabled"), **ACT_READS,
           **MUL_READS, **ADD_READS},
)  # fmt: skip
def _group_norm(graph: Graph, node: Node) -> list[Match] | Reject:
    """GroupNorm [+ activation [+ FiLM]] of a ``[1, C, ...]`` tensor."""
    a = node.arguments()
    x, groups, gamma, beta, eps = (
        a["input"], a["num_groups"], a["weight"], a["bias"], a["eps"]
    )  # fmt: skip
    shape = shape_of(graph, x)
    if len(shape) < 3 or shape[0] != 1:
        return Reject(f"input {list(shape)} (the kernel takes [1, C, ...])")
    channels, steps = shape[1], math.prod(shape[2:])
    affine = [
        Binding("gamma", gamma) if gamma is not None else const("gamma", np.ones(channels)),
        Binding("beta", beta) if beta is not None else const("beta", np.zeros(channels)),
    ]
    act = following_act(graph, node.out, ACT.values())
    film = _film(graph, act.out) if act is not None else None
    if act is None:
        film = _film(graph, node.out)

    def build(act: Node | None, film: tuple[Node, Node, str, str] | None) -> Match:
        covered, last = [node.name], node.out
        code = 0
        if act is not None:
            code, last = ACT[act.op], act.out
            covered.append(act.name)
        if film is None:
            rows = [const("scale", np.ones(channels)), const("bias", np.zeros(channels))]
        else:
            mul, add, scale, bias = film
            covered += [mul.name, add.name]
            last = add.out
            rows = [Binding("scale", scale, flat), Binding("bias", bias, flat)]
        params = {"channels": channels, "T": steps, "groups": groups,
                  "eps": float(np.float32(eps)), "film": film is not None, "act": code, "w64": 0}  # fmt: skip
        label = f"GroupNorm({groups})"
        label += f"+{ACT_NAMES[code]}" if code else ""
        label += " +FiLM" if film else ""
        return Match(
            "groupnorm_mish_tm",
            params,
            tuple(covered),
            (Binding("x", x, pixels), *affine, *rows),
            (Binding("y", last, pixels),),
            f"{label} {channels} @T{steps}",
        )

    out = [build(act, film)]
    if film is not None:
        out.append(build(act, None))
    if act is not None:
        out.append(build(None, None))
    return out


@pattern(
    "linear_act",
    [LINEAR],
    reads={LINEAR: ("input", "weight", "bias"), "aten.mish.default": ("self",),
           "aten.relu.default": ("self",)},
    priority=0,
)  # fmt: skip
def _linear(graph: Graph, node: Node) -> list[Match] | Reject:
    """``act_out(act_in(x) @ W^T + b)`` of a ``[B, F]`` input."""
    a = node.arguments()
    x, w, b = a["input"], a["weight"], a["bias"]
    xs, ws = shape_of(graph, x), shape_of(graph, w)
    if len(xs) != 2:
        return Reject(f"input {list(xs)} (linear_act takes [B, F])")
    before = producer_act(graph, x, INPUT_ACTS)
    after = following_act(graph, node.out, (1, 2))
    bias = Binding("b", b) if b is not None else const("b", np.zeros(ws[0]))

    def build(before: Node | None, after: Node | None) -> Match:
        covered, src, last = [node.name], x, node.out
        act_in = act_out = 0
        if before is not None:
            act_in, src = ACT[before.op], before.args[0]
            covered.insert(0, before.name)
        if after is not None:
            act_out, last = ACT[after.op], after.out
            covered.append(after.name)
        params = {"batch": xs[0], "in_features": ws[1], "out_features": ws[0],
                  "act_in": act_in, "act_out": act_out}  # fmt: skip
        label = f"Linear {ws[1]}->{ws[0]}"
        if act_in:
            label = f"{ACT_NAMES[act_in]} -> {label}"
        if act_out:
            label = f"{label} -> {ACT_NAMES[act_out]}"
        return Match(
            "linear_act",
            params,
            tuple(covered),
            (Binding("x", src), Binding("w", w), bias),
            (Binding("y", last),),
            label,
        )

    options = [(before, after), (before, None), (None, after), (None, None)]
    seen: list[tuple[Node | None, Node | None]] = []
    for option in options:
        if option not in seen:
            seen.append(option)
    return [build(*o) for o in seen]
