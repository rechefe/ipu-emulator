"""Depth Anything V2-Small (vits) on the IPU kernels, FP32, 1 GHz, at 518 px and 266 px.

[V] from the official repo's dpt.py / vits config, recalled: DINOv2 ViT-S/14 (d 384, 12 layers,
6 heads x 64, MLP 1536), 518x518 -> 37x37 = 1369 patches (+ cls), intermediate layers
[2, 5, 8, 11]; DPT head features 64, out_channels [48, 96, 192, 384]: 1x1 proj, resize (ConvT
4x4 s4 / ConvT 2x2 s2 / id / conv3x3 s2), layer_rn 3x3 -> 64, 4 FeatureFusionBlocks
(ResidualConvUnit = relu, conv3x3, relu, conv3x3, + skip; bilinear x2; 1x1 out_conv), head:
conv3x3 64->32, bilinear to the image size, conv3x3 32->32 relu, conv1x1 32->1 relu. [M]: the
266 px robot deployment (19x19 tokens).

[E]: bilinear x2 (5 words an output pixel), ConvTranspose pixel shuffle (1 cycle an output
pixel a tile), as gemm + shuffle (cout < 128: the gemm form is the cheaper one).
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    convert_cycles,
    cycles_of,
)

ID = "depth_anything_v2"
TITLE = "Depth Anything V2-Small"
DOCS_M = 478.4
PORTED_M = 478.2
DOCS_NOTE = "the router puts layer2_rn / layer3_rn on conv2d_cm_s1 (-3.8 M); the docs 478.4 also started from a 482.0 base (this script's base is 482.7)"
VARIANTS = {"px266": "266 px"}

ENCODER, REASSEMBLE, REFINE, DEPTH = (
    "ViT-S/14 encoder",
    "DPT reassemble + layer_rn",
    "RefineNet x4",
    "Depth head",
)
D, HEADS, HEAD_DIM, FFN, LAYERS = 384, 6, 64, 1536, 12
OUT_CHANNELS = [48, 96, 192, 384]


def _encoder(m: Model, img: int, g: int) -> None:
    t = g * g + 1
    m.at(ENCODER)
    patch = cycles_of("linear", "patchify_tm")(dict(patch=14, channels=3, height=img, width=img))
    m.add("patchify 14x14x3 on chip", "patchify_tm", 1, patch)
    m.gemm("patch embed 588->384 +b +pos", (g * g, 588, D), has_bias=True, has_residual=True)
    m.ln("LN x2 / layer + final x4 taps", 2 * LAYERS + 4, t, D)
    for nm in ("q", "k K^T", "v V^T"):
        m.gemm(f"{nm} (x12)", (t, D, D), LAYERS, has_bias=True, cm_out=nm != "q")
    m.attn(f"{HEADS}x{HEAD_DIM} {t}x{t}", Att(HEADS, HEAD_DIM, t, t), LAYERS)
    m.gemm("out_proj +res", (t, D, D), LAYERS, has_bias=True, has_residual=True)
    m.gemm("fc1 gelu", (t, D, FFN), LAYERS, has_bias=True, act_out=4)
    m.gemm("fc2 +res", (t, FFN, D), LAYERS, has_bias=True, has_residual=True)


def _reassemble(m: Model, g: int) -> list[int]:
    px = g * g
    m.at(REASSEMBLE)
    for i, c in enumerate(OUT_CHANNELS):
        m.gemm(f"proj{i + 1} 1x1 384->{c} (tokens, tm)", (px, D, c), has_bias=True)
    m.gemm("resize1 ConvT 4x4 s4 48->48 as gemm 48->768", (px, 48, 48 * 16), has_bias=True)
    m.add("resize1 pixel-shuffle (tm regroup) [E]", "[E] no kernel", 1, 4 * px * 4, 0, " [E]")
    m.gemm("resize2 ConvT 2x2 s2 96->96 as gemm 96->384", (px, 96, 96 * 4), has_bias=True)
    m.add("resize2 pixel-shuffle [E]", "[E] no kernel", 1, 2 * px * 2, 0, " [E]")
    sizes = [4 * g, 2 * g, g, (g + 1) // 2]
    m.conv("resize4 conv3x3 s2 384->384", Conv(D, D, g, g, 3, 2, 1))
    for i, (c, s) in enumerate(zip(OUT_CHANNELS, sizes, strict=True)):
        m.conv(f"layer{i + 1}_rn 3x3 {c}->64 @{s}x{s}", Conv(c, 64, s, s, 3, 1, 1))
    return sizes


def _refine(m: Model, sizes: list[int]) -> int:
    m.at(REFINE)
    for lvl, (s, has_skip) in enumerate(
        zip([sizes[3], sizes[2], sizes[1], sizes[0]], [0, 1, 1, 1], strict=True)
    ):
        nm = f"refinenet{4 - lvl} @{s}x{s}"
        for unit in (("RCU1",) if has_skip else ()) + ("RCU2",):
            m.conv(f"{nm} {unit} conv a", Conv(64, 64, s, s, 3, 1, 1, act=1))
            m.conv(f"{nm} {unit} conv b (+skip)", Conv(64, 64, s, s, 3, 1, 1, res=1))
        so = sizes[2 - lvl] if lvl < 3 else 2 * s
        m.add(
            f"{nm} bilinear x2 -> {so}x{so} (64 ch) [E]", "[E] no kernel", 1, 5 * so * so, 0, " [E]"
        )
        m.conv(f"{nm} out_conv 1x1 @{so}x{so}", Conv(64, 64, so, so, 1, 1, 0))
    return 2 * sizes[0]


def _small_conv(m: Model, name: str, conv: Conv) -> None:
    """A 3x3 conv with few output channels: tm router vs conv2d_cm_smallcout + converts."""
    tm = Model().at(m.current)
    tm.conv(name + " (tm)", Conv(conv.cin, conv.cout, conv.h, conv.w, 3, 1, 1, conv.act, cm=False))
    cm = Model().at(m.current)
    small = cycles_of("convolutions", "conv2d_cm_smallcout")
    h, c = conv.h, conv
    cm.add(
        f"tm->cm convert {c.cin} ch @{h}x{h}",
        "cm_tm_convert_bf",
        1,
        convert_cycles(c.cin, h, h, True),
    )
    geo = dict(cin=c.cin, cout=c.cout, h=h, w=h, k=3, acc=False, extra=0)
    cm.add(name + " (cm, pixels in lanes)", "conv2d_cm_smallcout", 1, small(geo), c.macs)
    cm.add(
        f"cm->tm convert {c.cout} ch @{h}x{h}",
        "cm_tm_convert_bf",
        1,
        convert_cycles(c.cout, h, h, False),
    )
    m.extend(cm if cm.cycles() < tm.cycles() else tm)


def _head(m: Model, s1: int, img: int) -> None:
    m.at(DEPTH)
    _small_conv(m, f"conv3x3 64->32 @{s1}x{s1}", Conv(64, 32, s1, s1))
    m.add(f"bilinear {s1}->{img} (32 ch, tm) [E]", "[E] no kernel", 1, 5 * img * img, 0, " [E]")
    _output_convs(m, img)


def _output_convs(m: Model, img: int) -> None:
    """conv3x3 32->32 relu then conv1x1 32->1 relu: both token-major, or one cm chain."""
    small = cycles_of("convolutions", "conv2d_cm_smallcout")
    pw = cycles_of("convolutions", "pwconv2d_cm")
    tm = Model().at(m.current)
    tm.conv(f"conv3x3 32->32 relu @{img}x{img} (tm)", Conv(32, 32, img, img, act=1, cm=False))
    tm.conv("conv1x1 32->1 relu (tm)", Conv(32, 1, img, img, 1, 1, 0, act=1, cm=False))
    cm = Model().at(m.current)
    cm.add(
        f"tm->cm convert 32 ch @{img}x{img}",
        "cm_tm_convert_bf",
        1,
        convert_cycles(32, img, img, True),
    )
    geo = dict(cin=32, cout=32, h=img, w=img, k=3, acc=False, extra=0)
    cm.add(
        f"conv3x3 32->32 @{img}x{img} (cm; relu [E] not fused)",
        "conv2d_cm_smallcout",
        1,
        small(geo),
        32 * 32 * 9 * img * img,
    )
    cyc = pw(dict(cin=32, cout=1, h=img, w=img, pad=1, act=2, res=False))
    cm.add("conv1x1 32->1 relu (cm)", "pwconv2d_cm", 1, cyc, 32 * img * img)
    m.extend(cm if cm.cycles() < tm.cycles() else tm)


def build(img: int = 518) -> Model:
    g = img // 14
    m = Model(f"{TITLE} {img} px")
    _encoder(m, img, g)
    sizes = _reassemble(m, g)
    s1 = _refine(m, sizes)
    _head(m, s1, img)
    return m


def px266() -> Model:
    return build(266)
