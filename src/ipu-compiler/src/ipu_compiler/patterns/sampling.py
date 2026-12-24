"""Maps made larger, pixel-major: bilinear resizing (feature pyramids, depth
heads) and the transposed convolution whose stride is its kernel (a decoder's
upscaling). Nearest upsampling is index ops (:mod:`ipu_compiler.rewrite`)."""

from __future__ import annotations

import numpy as np

from ipu_compiler.capture import Graph, Node
from ipu_compiler.patterns.conv2d import (
    BATCH_NORM,
    BN_READS,
    CONV_READS,
    CONVOLUTION,
    batch_norm_after,
)
from ipu_compiler.patterns.core import (
    Binding,
    Match,
    Reject,
    const,
    pattern,
    pixel_major,
    shape_of,
    sole,
)

BILINEAR = "aten.upsample_bilinear2d.vec"
RELU = "aten.relu.default"


@pattern(
    "resize_bilinear",
    [BILINEAR],
    reads={BILINEAR: ("input", "output_size", "align_corners", "scale_factors")},
)
def resize_bilinear(graph: Graph, node: Node) -> list[Match] | Reject:
    """``interpolate(x, mode="bilinear")`` of one image."""
    a = node.arguments()
    x = a["input"]
    batch, channels, h, w = shape_of(graph, x)
    h_out, w_out = shape_of(graph, node.out)[2:]
    if batch != 1:
        return Reject(f"batch {batch} (the kernel: one image)")
    by = a["scale_factors"]
    if by is not None and (h * by[0], w * by[1]) != (h_out, w_out) and not a["align_corners"]:
        return Reject(f"scales {list(by)} that are not the sizes' ratio (the kernel samples by it)")
    params = {"channels": channels, "h_in": h, "w_in": w, "h_out": h_out, "w_out": w_out,
              "align_corners": int(a["align_corners"])}  # fmt: skip
    return [
        Match(
            "resize_bilinear",
            params,
            (node.name,),
            (Binding("x", x, pixel_major),),
            (Binding("y", node.out, pixel_major),),
            f"Bilinear {channels} @{h}x{w} -> {h_out}x{w_out}",
        )
    ]


@pattern(
    "conv_transpose2d",
    [CONVOLUTION],
    reads={CONVOLUTION: CONV_READS, BATCH_NORM: BN_READS, RELU: ("self",)},
)
def conv_transpose2d(graph: Graph, node: Node) -> list[Match] | Reject:
    """``[relu](bn(conv_transpose2d(x)))``, its stride its kernel, no padding."""
    a = node.arguments()
    x, w, b = a["input"], a["weight"], a["bias"]
    xs, ws = shape_of(graph, x), shape_of(graph, w)
    if not a["transposed"] or len(xs) != 4:
        return Reject("not a transposed 2-d convolution")
    k = ws[2]
    if xs[0] != 1 or a["groups"] != 1 or any(d != 1 for d in a["dilation"]):
        return Reject(f"batch {xs[0]}, groups {a['groups']}, dilation {list(a['dilation'])}")
    if ws[2:] != (k, k) or list(a["stride"]) != [k, k]:
        return Reject(f"kernel {list(ws[2:])}, stride {list(a['stride'])} (the kernel: equal)")
    if any(a["padding"]) or any(a["output_padding"]):
        return Reject(f"padding {list(a['padding'])}, {list(a['output_padding'])} (the kernel: 0)")
    cin, cout = ws[:2]
    covered, last = [node.name], node.out
    weight = Binding("w", w)
    bias = Binding("b", b) if b is not None else const("b", np.zeros(cout))
    norm = batch_norm_after(graph, node.out)
    data = [np.zeros(cout) if v is None else graph.values[v].data for v in (w, b)]
    if norm is not None and data[0] is not None and data[1] is not None:
        bn, scale, shift = norm
        weight = const("w", data[0] * np.broadcast_to(scale, (cout,))[None, :, None, None])
        bias = const("b", data[1] * scale + shift)
        covered, last = [*covered, bn.name], bn.out
    relu = sole(graph, last, RELU)

    def build(act: Node | None) -> Match:
        params = {"cin": cin, "cout": cout, "h_in": xs[2], "w_in": xs[3], "k": k,
                  "act": int(act is not None)}  # fmt: skip
        return Match(
            "conv_transpose2d",
            params,
            (*covered, *(() if act is None else (act.name,))),
            (Binding("x", x, pixel_major), weight, bias),
            (Binding("y", last if act is None else act.out, pixel_major),),
            f"ConvTranspose2d {cin}->{cout} k{k} @{xs[2]}x{xs[3]}"
            + ("" if act is None else " +ReLU"),
        )

    return [build(relu), build(None)] if relu is not None else [build(None)]
