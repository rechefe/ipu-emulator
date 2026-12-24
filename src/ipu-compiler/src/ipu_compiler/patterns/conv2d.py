"""2-d CNN ops on the pixel-major kernels (``[H, W, C]``: a pixel's channels
in the lanes): convolution (dense and depthwise) with an inference BatchNorm
folded into its weights, a residual add and an activation fused; max pooling;
the mean pixel or token, and the largest token.

The weights a convolution kernel takes, ``wb = [W flattened | b]``, are made
at compile time from the graph's parameters: a BatchNorm after the
convolution is folded in there (``W * g / sqrt(var + eps)``), the way
inference compilers do, so it costs nothing at run time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.core import (
    ADD_READS,
    Binding,
    Match,
    Reject,
    const,
    epilogues,
    pattern,
    pixel_major,
    pixels,
    rows,
    shape_of,
    sole,
)
from ipu_compiler.patterns.linear import residual_of
from ipu_isa.geometry import LANES

#: The pixel-major convolutions' ``act`` codes.
ACT = {"aten.relu.default": 1, "aten.silu.default": 2}
_NAMES = {0: "", 1: "+ReLU", 2: "+SiLU"}

#: The storage variants every candidate is offered in: ``(x_p64, y_p64)``, 1
#: keeping that tensor two pixels a row (the P64 kernels take them; the others
#: refuse them), so layout can choose the storage a neighbour reads in place.
P64 = tuple(product((0, 1), repeat=2))

#: Each channel-major kernel's ``act`` codes (by the activation fused).
_CM_ACT = {
    "pwconv2d_cm": {"aten.silu.default": 1, "aten.relu.default": 2},
    "dwconv2d_cm": {"aten.silu.default": 1, "aten.relu.default": 2},
    "conv2d_cm_s1": {"aten.silu.default": 1},
    "conv2d_cm_s2": {"aten.silu.default": 1},
    "conv2d_cm_cps": {"aten.relu.default": 1},
}
#: The pad rings a cm plane is offered with (the ring its readers need: a
#: 5x5 depthwise reads 2); layout picks the one its neighbours store.
RINGS = (1, 2)


BATCH_NORM = "aten._native_batch_norm_legit_no_training.default"
CONVOLUTION = "aten.convolution.default"

#: A convolution's arguments: every one read (none has a default).
CONV_READS = ("input", "weight", "bias", "stride", "padding", "dilation", "transposed",
              "output_padding", "groups")  # fmt: skip
#: An inference BatchNorm's: ``momentum`` is training's, read and ignored.
BN_READS = ("input", "weight", "bias", "running_mean", "running_var", "momentum", "eps")


def channel_major(a: np.ndarray) -> np.ndarray:
    """``[1, C, H, W]`` -> ``[C, H, W]``."""
    return a[0]


def _data(graph: Graph, value: object) -> np.ndarray | None:
    return graph.values[value].data if isinstance(value, str) else None


def batch_norm_after(graph: Graph, value: str) -> tuple[Node, np.ndarray, np.ndarray] | None:
    """The inference BatchNorm reading ``value`` alone, as a per-channel
    ``(scale, shift)``: ``bn(y) = y * scale + shift``."""
    bn = sole(graph, value, BATCH_NORM)
    terms = None if bn is None else batch_norm_terms(graph, bn)
    return None if bn is None or terms is None else (bn, *terms)


def batch_norm_terms(graph: Graph, bn: Node) -> tuple[np.ndarray, np.ndarray] | None:
    """``(scale, shift)`` a channel of an inference BatchNorm with constant statistics."""
    if bn.item != 0:
        return None
    a = bn.arguments()
    gamma, beta = _data(graph, a["weight"]), _data(graph, a["bias"])
    mean, var = _data(graph, a["running_mean"]), _data(graph, a["running_var"])
    if mean is None or var is None:
        return None
    if (a["weight"] is not None and gamma is None) or (a["bias"] is not None and beta is None):
        return None  # an affine weight computed in the graph: not foldable
    eps = a["eps"]
    scale = (gamma if gamma is not None else 1.0) / np.sqrt(var + eps)
    shift = (beta if beta is not None else 0.0) - mean * scale
    return scale, shift


def _weights(
    graph: Graph, node: Node, cout: int
) -> tuple[np.ndarray, tuple[Node, np.ndarray, np.ndarray] | None] | Reject:
    """The kernel's ``wb = [W flattened | b]``, a following BatchNorm folded in."""
    a = node.arguments()
    w, b = a["weight"], a["bias"]
    weight = _data(graph, w)
    bias = _data(graph, b) if b is not None else np.zeros(cout)
    if weight is None or bias is None:
        return Reject("weights computed in the graph (the kernel's are made at compile time)")
    bn = batch_norm_after(graph, node.out)
    if bn is not None:
        weight = weight * bn[1][:, None, None, None]
        bias = bias * bn[1] + bn[2]
    return np.concatenate([weight.reshape(cout, -1), bias[:, None]], axis=1), bn


@pattern(
    "conv2d",
    [CONVOLUTION],
    reads={CONVOLUTION: CONV_READS, BATCH_NORM: BN_READS, **ADD_READS,
           **{op: ("self",) for op in ACT}},
    emits=("dwconv2d", *_CM_ACT),
)  # fmt: skip
def conv2d(graph: Graph, node: Node) -> list[Match] | Reject:
    """``act(bn(conv(x)) [+ r])``, batch 1, dense or depthwise."""
    a = node.arguments()
    x, w, stride, padding, groups = a["input"], a["weight"], a["stride"], a["padding"], a["groups"]
    xs, ws = shape_of(graph, x), shape_of(graph, w)
    if len(xs) != 4:
        return Reject(f"{len(xs) - 2}-d convolution (this pattern: 2-d)")
    if xs[0] != 1 or a["transposed"] or any(d != 1 for d in a["dilation"]):
        return Reject(
            f"batch {xs[0]}, transposed={a['transposed']}, dilation={list(a['dilation'])}"
        )  # output_padding: a transposed convolution's alone
    cin, h, wd = xs[1:]
    cout, kh, kw = ws[0], ws[2], ws[3]
    depthwise = groups == cin == cout and groups > 1
    if groups != 1 and not depthwise:
        return Reject(f"groups={groups} (dense or depthwise only)")
    folded = _weights(graph, node, cout)
    if isinstance(folded, Reject):
        return folded
    wb, bn = folded
    head = [node.name] + ([bn[0].name] if bn else [])
    base = bn[0].out if bn else node.out
    residual = None if depthwise else residual_of(graph, base)
    geometry = {"h_in": h, "w_in": wd, "kh": kh, "kw": kw, "sh": stride[0], "sw": stride[1],
                "ph": padding[0], "pw": padding[1]}  # fmt: skip

    def build(res: tuple[Node, str] | None, act: Node | None) -> list[Match]:
        covered, last = list(head), base
        inputs = [Binding("x", x, pixel_major), const("wb", wb)]
        if res is not None:
            covered.append(res[0].name)
            last = res[0].out
            inputs.append(Binding("r", res[1], pixel_major))
        code = 0
        if act is not None:
            code = ACT[act.op]
            covered.append(act.name)
            last = act.out
        label = f"{'DWConv' if depthwise else 'Conv'}2d {cin}->{cout} {kh}x{kw} s{'x'.join(map(str, stride)) if stride[0] != stride[1] else stride[0]}"
        label += f" @{h}x{wd}" + (" +BN" if bn else "") + (" +residual" if res else "")
        label += _NAMES[code]
        shape = {"channels": cin} if depthwise else {"cin": cin, "cout": cout}
        shape |= geometry | {"act": code} | ({} if depthwise else {"residual": res is not None})
        found = [
            Match("dwconv2d" if depthwise else "conv2d", shape | {"x_p64": xp, "y_p64": yp},
                  tuple(covered), tuple(inputs), (Binding("y", last, pixel_major),),
                  label + (" x64" if xp else "") + (" y64" if yp else ""))
            for xp, yp in P64
        ]  # fmt: skip
        found += _whole_tiles(found[0], wb)
        if depthwise and code == 0:
            found += _channel_major(found[0], x, wb, kh, kw)
        if kh != kw:
            return found
        cm = _Conv(depthwise, cin, cout, h, wd, kh, stride, padding, x, wb, label)
        return found + cm.candidates(tuple(covered), last, res, act)

    after = residual[0].out if residual is not None else base
    act = sole(graph, after)
    act = act if act is not None and act.op in ACT else None
    return [m for r, a in epilogues(residual, act) for m in build(r, a)]


def _whole_tiles(found: Match, wb: np.ndarray) -> list[Match]:
    """The dense convolution with ``cin`` rounded up to whole rows, the weights of
    the channels added 0 (``conv2d_tm``: more than 128 channels in whole rows).
    ``x``'s rows are the same: they are 0 past its channels. None where the
    kernel takes ``cin`` as it is."""
    cin, cout = found.params.get("cin", 0), found.params.get("cout", 0)
    if cin <= LANES or cin % LANES == 0 or found.params["kw"] == 1:
        return []
    short = -cin % LANES
    taps = wb[:, :-1].reshape(cout, cin, -1)
    padded = np.pad(taps, ((0, 0), (0, short), (0, 0))).reshape(cout, -1)

    def view(a: np.ndarray) -> np.ndarray:
        return np.pad(pixel_major(a), ((0, 0), (0, 0), (0, short)))

    inputs = tuple(replace(b, view=view) if b.tensor == "x" else b for b in found.inputs)
    inputs = tuple(
        const("wb", np.concatenate([padded, wb[:, -1:]], axis=1)) if b.tensor == "wb" else b
        for b in inputs
    )
    return [replace(found, params=found.params | {"cin": cin + short}, inputs=inputs)]


def _channel_major(found: Match, x: str, wb: np.ndarray, kh: int, kw: int) -> list[Match]:
    """The depthwise convolution as the channel-major stride-2 kernels take it
    (``depthwise_conv_stride2_{16,128,narrow}``: ``x`` and ``out`` as
    ``[C, H, W]``, ``filters = [bias | 9 taps]`` a row a channel), when they
    can: a 3x3 convolution with no bias and no activation (the kernels have
    neither). The registry's other depthwise kernels refuse these bindings
    (:func:`ipu_compiler.selection._binds`), as these kernels refuse the
    pixel-major ones."""
    taps = wb[:, :-1]
    if (kh, kw) != (3, 3) or np.any(wb[:, -1] != 0):
        return []
    filters = np.concatenate([wb[:, -1:], taps], axis=1)
    inputs = (Binding("x", x, channel_major), const("filters", filters))
    out = found.outputs[0].value
    return [
        Match(
            found.op, found.params | {"x_p64": 0, "y_p64": 0}, found.nodes, inputs,
            (Binding("out", out, channel_major),), found.label + " [channel-major]",
        )
    ]  # fmt: skip


def _column_phases(a: np.ndarray) -> np.ndarray:
    """``[1, C, H, 2 W]`` -> ``[2 C, H, W]``: ``[p C + c, i, m] = a[0, c, i, 2 m + p]``."""
    c, h, w2 = a.shape[1:]
    return a[0].reshape(c, h, w2 // 2, 2).transpose(3, 0, 1, 2).reshape(2 * c, h, w2 // 2)


@dataclass(frozen=True)
class _Conv:
    """A convolution's candidates on the channel-major kernels (pixels in the
    lanes, a channel's plane with a zero pad ring: ``pwconv2d_cm``'s cm plane),
    each where its kernel computes exactly the convolution."""

    depthwise: bool
    cin: int
    cout: int
    h: int
    w: int
    k: int
    stride: list[int]
    padding: list[int]
    x: str
    wb: np.ndarray
    label: str

    def candidates(
        self, covered: tuple[str, ...], last: str, res: tuple[Node, str] | None, act: Node | None
    ) -> list[Match]:
        found = []
        for op, params, view in self._kernels(res is not None):
            codes = _CM_ACT[op]
            if act is not None and act.op not in codes:
                continue
            params = params | {"act": codes[act.op] if act is not None else 0}
            inputs = [Binding("x", self.x, view), const("wb", self.wb)]
            if res is not None:
                inputs.append(Binding("r", res[1], channel_major))
            found.append(
                Match(op, params, covered, tuple(inputs), (Binding("y", last, view),),
                      f"{self.label} [{op}]")
            )  # fmt: skip
        return found

    def _kernels(self, residual: bool) -> list[tuple[str, dict[str, Any], Any]]:
        """``(op, params, view)`` of each kernel that computes this convolution."""
        s, p, k = tuple(self.stride), tuple(self.padding), self.k
        if self.depthwise:
            if k not in (3, 5) or s != (1, 1) or p != ((k - 1) // 2,) * 2 or residual:
                return []
            plane = {"channels": self.cin, "h": self.h, "w": self.w, "k": k}
            return [("dwconv2d_cm", plane | {"pad": r}, channel_major) for r in RINGS if r >= p[0]]
        dense = {"cin": self.cin, "cout": self.cout}
        if k == 1 and s == (1, 1) and p == (0, 0):
            plane = dense | {"h": self.h, "w": self.w, "res": residual}
            return [("pwconv2d_cm", plane | {"pad": r}, channel_major) for r in RINGS]
        if k != 3 or p != (1, 1) or residual:
            return []
        if s == (1, 1):
            out = [("conv2d_cm_s1", dense | {"h": self.h, "w": self.w, "pad": 1}, channel_major)]
            if self.w % 2 == 0:
                cps = dense | {"h": self.h, "w": self.w // 2, "pad": 1}
                out.append(("conv2d_cm_cps", cps, _column_phases))
            return out
        if s == (2, 2) and self.h % 2 == 0 and self.w % 2 == 0:
            return [("conv2d_cm_s2", dense | {"ho": self.h // 2, "wo": self.w // 2}, channel_major)]
        return []


MAX_POOL = "aten.max_pool2d_with_indices.default"


@pattern(
    "maxpool2d_tm_ct",
    [MAX_POOL],
    reads={MAX_POOL: ("self", "kernel_size", "stride", "padding")},  # dilation 1, floor
)
def max_pool(graph: Graph, node: Node) -> list[Match] | Reject:
    """``MaxPool2d(3, 2, 1)`` or ``MaxPool2d(2, 2)``, batch 1."""
    if node.item != 0:
        return Reject("the pooling indices are read")
    a = node.arguments()
    x, kernel, padding = a["self"], a["kernel_size"], a["padding"]
    stride = a["stride"] or kernel
    xs = shape_of(graph, x)
    geometry = (tuple(kernel), tuple(stride), tuple(padding))
    k = {((3, 3), (2, 2), (1, 1)): 3, ((2, 2), (2, 2), (0, 0)): 2}.get(geometry)  # type: ignore[call-overload]
    if k is None or len(xs) != 4 or xs[0] != 1:
        return Reject(f"max pool k={list(kernel)} s={list(stride)} p={list(padding)} of {list(xs)}")
    return [
        Match(
            "maxpool2d_tm_ct",
            {"channels": xs[1], "h_in": xs[2], "w_in": xs[3], "k": k},
            (node.name,),
            (Binding("x", x, pixel_major),),
            (Binding("y", node.out, pixel_major),),
            f"MaxPool2d k{k} s2 {xs[1]} @{xs[2]}x{xs[3]}",
        )
    ]


def _one_row(a: np.ndarray) -> np.ndarray:
    return a.reshape(1, -1)


MAX = "aten.max.dim"
AMAX = "aten.amax.default"


@pattern(
    "maxpool_points", [MAX, AMAX], reads=dict.fromkeys((MAX, AMAX), ("self", "dim", "keepdim"))
)
def maxpool_points(graph: Graph, node: Node) -> list[Match] | Reject:
    """The largest token of each ``[L, C]`` (PointNet's max over the points)."""
    a = node.arguments()
    x, dims = a["self"], a["dim"]
    xs = shape_of(graph, x)
    over = {d % len(xs) for d in (dims if isinstance(dims, list | tuple) else [dims])}
    if node.op == MAX and (node.item != 0 or any(u.item == 1 for u in _results(graph, node))):
        return Reject("the largest token's index is read (the kernel gives its value)")
    if len(xs) < 2 or over != {len(xs) - 2} or math.prod(xs[:-2]) > 64:
        return Reject(f"max over {sorted(over)} of {list(xs)} (the kernel: over L of [.., L, C])")
    frames, points, channels = math.prod(xs[:-2]), *xs[-2:]

    def lanes(v: np.ndarray) -> np.ndarray:
        """``[.., L, C]`` -> ``[C, frames L]``, each frame from a tile's first lane."""
        full = -(-points // LANES) * LANES
        v = np.pad(v.reshape(frames, points, channels), ((0, 0), (0, full - points), (0, 0)))
        return v.reshape(-1, channels).T

    return [
        Match(
            "maxpool_points",
            {"channels": channels, "frames": frames, "points": points},
            (node.name,),
            (Binding("x", x, lanes),),
            (Binding("y", node.out, lambda v: v.reshape(frames, channels)),),
            f"max of {points} tokens x {channels}" + (f", {frames} times" if frames > 1 else ""),
        )
    ]


def _results(graph: Graph, node: Node) -> list[Node]:
    """The nodes that are ``node``'s op on the same input: its other results."""
    return [n for n in graph.nodes if n.op == node.op and n.args == node.args]


@pattern("global_avgpool", ["aten.mean.dim"], reads={"aten.mean.dim": ("self", "dim", "keepdim")})
def global_avgpool(graph: Graph, node: Node) -> list[Match] | Reject:
    """The mean over every axis but the channels' (kept dims or not: one row),
    which are axis 1 (``x.mean((2, 3))`` of ``[1, C, H, W]``) or the last (the
    mean token of ``[1, L, C]``)."""
    a = node.arguments()
    x, dims = a["self"], a["dim"] or []
    xs = shape_of(graph, x)
    over = {d % len(xs) for d in dims}
    left = {i for i, n in enumerate(xs) if n > 1 and i not in over}
    last = len(xs) - 1
    if left <= {last} and last not in over and len(xs) > 1:
        axis, view = last, rows
    elif left <= {1} and 1 not in over and len(xs) > 2 and xs[0] == 1:
        axis, view = 1, pixels
    else:
        return Reject(f"mean over {list(dims)} of {list(xs)} (the kernel: over all but one axis)")
    channels = xs[axis]
    count = math.prod(xs) // channels
    return [
        Match(
            "global_avgpool",
            {"pixels": count, "channels": channels},
            (node.name,),
            (Binding("x", x, view),),
            (Binding("y", node.out, _one_row),),
            f"GlobalAvgPool {channels} "
            + (f"@{xs[2]}x{xs[3]}" if view is pixels and len(xs) == 4 else f"x{count}"),
        )
    ]
