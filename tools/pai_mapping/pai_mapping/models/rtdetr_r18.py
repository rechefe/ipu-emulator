"""RT-DETR-R18 at 640x640 (ultralytics rtdetr-resnet18), FP32, 1 GHz. [M]: recalled.

ResNet-vd 18 backbone (3x3 stem 32 / 32 / 64), AIFI (1 encoder layer, d 256, 8 heads, FFN
1024) on the 400 S5 tokens, CCFM (1x1 projections to 256, 4 RepC3 with 3 RepConv 3x3 each),
decoder 3 layers x 300 queries (self-attention 8x32; deformable cross-attention 8 heads x
3 levels x 4 points over the 8400 memory tokens; FFN 1024), query selection top-300 of 8400.

Route: the conv router; the stem pair at 320x320 on the cheaper of the tm and cm paths;
deform_attn_tm (3 levels x 4 points, reference boxes) for the sampling. [E] vd shortcut
avg-pool (costed as maxpool2d_tm), value_proj's V^T write, concat repack, nearest x2.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    convert_cycles,
    cycles_of,
    gather_rows_cycles,
    kernel_test,
    pool_cycles,
)

ID = "rtdetr_r18"
TITLE = "RT-DETR-R18 (640^2)"
DOCS_M = 365.0
PORTED_M = 363.4
DOCS_NOTE = "the conv router now also takes conv2d_tm_agg / cm routes in the backbone and the CCFM (-1.6 M); the deform_attn_tm step matches the docs"

BACKBONE, ENCODER, DECODER, HEADS = (
    "ResNet-vd18 backbone",
    "Hybrid encoder (AIFI + CCFM)",
    "Decoder 3L x 300 queries",
    "Query selection + heads",
)
D, QUERIES, MEMORY = 256, 300, 8400


def _stem(m: Model) -> None:
    """3x3 stem; the 32->32 and 32->64 convs at 320x320 on the cheaper of tm and cm."""
    m.conv("stem 3x3 3->32 s2", Conv(3, 32, 640, 640, 3, 2, 1, act=1))
    tm = Model().at(m.current)
    tm.conv("stem 3x3 32->32 @320", Conv(32, 32, 320, 320, 3, 1, 1, act=1, cm=False))
    tm.conv("stem 3x3 32->64 @320", Conv(32, 64, 320, 320, 3, 1, 1, act=1, cm=False))
    cm = Model().at(m.current)
    small = cycles_of("convolutions", "conv2d_cm_smallcout")
    pack = kernel_test("convolutions", "pwconv2d_cm").PACK
    nb = pack.geometry(dict(h=320, w=320, pad=1))["nb"]
    cm.add("tm->cm convert 32 ch @320", "cm_tm_convert_bf", 1, convert_cycles(32, 320, 320, True))
    for co in (32, 64):
        geo = dict(cin=32, cout=co, h=320, w=320, k=3, acc=False, extra=0)
        cm.add(
            f"stem 3x3 32->{co} @320 (cm smallcout)",
            "conv2d_cm_smallcout",
            1,
            small(geo),
            32 * co * 9 * 320 * 320,
        )
        cm.add("  relu row pass [E]", "[E] ACTIVATE rows", 1, co * nb * 3, 0, " [E]")
    cm.add("cm->tm convert 64 ch @320", "cm_tm_convert_bf", 1, convert_cycles(64, 320, 320, False))
    m.extend(cm if cm.cycles() < tm.cycles() else tm)


def _backbone(m: Model) -> None:
    m.at(BACKBONE)
    _stem(m)
    m.add("maxpool 3x3 s2 -> 160", "maxpool2d_tm", 1, pool_cycles(64, 320, 320))
    h, cin = 160, 64
    for cout in (64, 128, 256, 512):
        for b in range(2):
            s = 2 if (b == 0 and cout != 64) else 1
            ho = (h + 2 - 3) // s + 1
            m.conv(f"{cout} b{b} conv1 s{s}", Conv(cin, cout, h, h, 3, s, 1, act=1))
            m.conv(
                f"{cout} b{b} conv2",
                Conv(cout, cout, ho, ho, 3, 1, 1, res=1 if (b or cin == cout) else 0),
            )
            if cin != cout:
                m.add(
                    f"{cout} b{b} vd shortcut avgpool 2x2 [E: maxpool proxy]",
                    "maxpool2d_tm",
                    1,
                    pool_cycles(cin, h, h),
                )
                m.conv(f"{cout} b{b} vd shortcut 1x1", Conv(cin, cout, ho, ho, 1, 1, 0))
            m.gated_residual(f"{cout} b{b} add+relu", 1, ho * ho, cout)
            h, cin = ho, cout


def _aifi_and_ccfm(m: Model) -> None:
    m.at(ENCODER)
    for cin, hh in ((128, 80), (256, 40), (512, 20)):
        m.conv(f"input_proj 1x1 {cin}->256 @{hh}", Conv(cin, D, hh, hh, 1, 1, 0))
    t5 = 400
    for nm in ("q", "k K^T", "v V^T"):
        m.gemm(f"AIFI {nm}", (t5, D, D), has_bias=True, cm_out=nm != "q")
    m.attn("AIFI 8x32 400x400", Att(8, 32, t5, t5))
    m.gemm("AIFI out +res", (t5, D, D), has_bias=True, has_residual=True)
    m.ln("AIFI LN x2", 2, t5, D)
    m.gemm("AIFI ffn1 gelu", (t5, D, 1024), has_bias=True, act_out=4)
    m.gemm("AIFI ffn2 +res", (t5, 1024, D), has_bias=True, has_residual=True)
    for tag, hh, down in (
        ("fpn1", 40, None),
        ("fpn2", 80, None),
        ("pan1", 40, 80),
        ("pan2", 20, 40),
    ):
        _ccfm_step(m, tag, hh, down)


def _ccfm_step(m: Model, tag: str, hh: int, down: int | None) -> None:
    if down:
        m.conv(f"down 3x3 s2 256 @{down}", Conv(D, D, down, down, 3, 2, 1, act=2))
    else:
        m.conv(f"lateral 1x1 256 @{hh // 2}", Conv(D, D, hh // 2, hh // 2, 1, 1, 0, act=2))
        m.upsample2(f"up {hh // 2}->{hh}", hh, D)
    m.repack(f"cat @{hh}", hh * hh, 512)
    m.conv(f"{tag} cv1 1x1 512->256 @{hh}", Conv(512, D, hh, hh, 1, 1, 0, act=2))
    m.conv(f"{tag} cv2 1x1 512->256 @{hh}", Conv(512, D, hh, hh, 1, 1, 0, act=2))
    m.conv(f"{tag} RepConv 3x3 256 x3 @{hh}", Conv(D, D, hh, hh, 3, 1, 1, act=2), 3)
    m.gated_residual(f"{tag} add cv1+cv2", 1, hh * hh, D)


def _decoder(m: Model) -> None:
    q = QUERIES
    m.at(HEADS)
    m.gemm("enc_output linear 256->256 over 8400 memory", (MEMORY, D, D), has_bias=True)
    m.ln("enc_output LN", 1, MEMORY, D)
    m.gemm("enc score head 256->80 over 8400", (MEMORY, D, 80), has_bias=True)
    m.add(
        "top-300 of 8400: HOST top-k, then gather_rows 300 rows",
        "gather_rows",
        1,
        gather_rows_cycles(q, D),
    )
    m.gemm(
        "enc bbox MLP 256->256->256->4 over 300 selected", (q, D, D), 2, has_bias=True, act_out=1
    )
    m.gemm("  ..4", (q, D, 4), has_bias=True)
    m.gemm("query_pos_head MLP 4->512->256", (q, 8, 512), has_bias=True, act_out=1)
    m.gemm("  ..2", (q, 512, D), has_bias=True)
    m.at(DECODER)
    shape = dict(levels=3, points=4, ref_groups=0, h0=80, w0=80, h1=40, w1=40, h2=20, w2=20)
    for i in range(3):
        t = f"L{i}"
        for nm in ("q", "k K^T", "v V^T"):
            m.gemm(f"{t} self {nm}", (q, D, D), has_bias=True, cm_out=nm != "q")
        m.attn(f"{t} self 8x32 {q}x{q}", Att(8, 32, q, q))
        m.gemm(f"{t} self out +res", (q, D, D), has_bias=True, has_residual=True)
        m.ln(f"{t} LN", 3, q, D)
        m.gemm(f"{t} deform value_proj 256->256 over 8400 tok", (MEMORY, D, D), has_bias=True)
        m.gemm(f"{t} sampling_offsets 256->192", (q, D, 192), has_bias=True)
        m.gemm(f"{t} attention_weights 256->96", (q, D, 96), has_bias=True)
        m.softmax_groups(f"{t} softmax over 12 per head", 1, q, 96, 12)
        m.deform(f"{t} deformable sampling (3 levels x 4 points)", 1, q, heads=8, **shape)
        m.gemm(f"{t} deform out 256->256 +res", (q, D, D), has_bias=True, has_residual=True)
        m.gemm(f"{t} ffn1 gelu", (q, D, 1024), has_bias=True, act_out=1)
        m.gemm(f"{t} ffn2 +res", (q, 1024, D), has_bias=True, has_residual=True)
        m.gemm(f"{t} bbox MLP 256->256->256->4", (q, D, D), 2, has_bias=True, act_out=1)
        m.gemm(f"{t} bbox ..4", (q, D, 4), has_bias=True)
    m.at(HEADS)
    m.gemm("final class head 256->80", (q, D, 80), has_bias=True)
    m.add("top-100 of 300x80 scores, box scale: HOST", "HOST", 1, 0)


def build() -> Model:
    m = Model(TITLE)
    _backbone(m)
    _aifi_and_ccfm(m)
    _decoder(m)
    return m
