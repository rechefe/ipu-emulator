"""BEVFormer-tiny (nuScenes), FP32, 1 GHz. [M]: configuration recalled, not fetched.

6 cameras at 480x800, ResNet-50 to C5, FPN to 256 channels at 15x25 (375 tokens a
camera), BEV 50x50 = 2500 queries, d 256, 8 heads, FFN 512; encoder 3 layers
(temporal self-attention over 2 BEV frames x 4 points, spatial cross-attention
1 level x 8 points over 6 cameras, only the hit queries), decoder 6 layers x 900
object queries; cls and reg branches a layer. NMS-free.

Route: layer1 on conv2d_cm_cps / pwconv2d_cm, the 7x7 stem as pwconv2d_cm over
host patches, its pool on maxpool2d_cm_cps; deform_attn_tm at its exact levels /
points / point references. [E] SCA hit lists: 800 queries a camera.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    cdiv,
    convert_cycles,
    cycles_of,
    gather_rows_cycles,
    kernel_test,
    load,
)

ID = "bevformer_tiny"
TITLE = "BEVFormer-tiny, 6 cameras 480x800, ResNet-50, BEV 50x50"
DOCS_M = 1834
PORTED_M = 1835
DOCS_NOTE = "the docs figure truncates 1,834.6 M (1,834,589,664 cycles)"

CAMS, H, W, D, BEV_Q, OBJ_Q, HIT = 6, 480, 800, 256, 2500, 900, 800
BB, FPN, TSA, SCA, FFN, DEC = (
    "Backbone R50 (6 cams)",
    "FPN",
    "Encoder TSA (3L)",
    "Encoder SCA (3L)",
    "Encoder FFN+LN (3L)",
    "Decoder (6L, 900 q)",
)


def _stem_and_layer1(m: Model) -> tuple[int, int]:
    """The stem on pwconv2d_cm, its pool on maxpool2d_cm_cps and layer1 on the cps route."""
    pw = cycles_of("convolutions", "pwconv2d_cm")
    cps = cycles_of("convolutions", "conv2d_cm_cps")
    pool = load("pooling/maxpool2d_cm_cps/pack.py")
    pool_cycles_cm = cycles_of("pooling", "maxpool2d_cm_cps")
    h, w = 120, 100  # layer1's cps planes: the pooled 120 x 200 map, two phases of 100 columns

    def pwc(cin, cout, act, res):
        return 2 * pw(dict(cin=cin, cout=cout, h=h, w=w, pad=1, act=act, res=res))

    nbx = pool.nbx({"h": h, "w": w})
    stem = dict(cin=147, cout=64, h=8 * nbx, w=128, pad=0, act=2, res=False)
    stem_macs = Conv(3, 64, H, W, 7, 2, 3).macs
    m.at(BB)
    m.add(
        "stem 7x7 s2 3->64 (pwconv2d_cm over host patches)",
        "pwconv2d_cm",
        CAMS,
        pw(stem),
        stem_macs,
    )
    m.add(
        "maxpool 3x3 s2 (to cps planes)",
        "maxpool2d_cm_cps",
        CAMS,
        pool_cycles_cm({"c": 64, "h": h, "w": w}),
    )
    macs = {
        "1x1 64->64": 64 * 64,
        "3x3 64": 64 * 64 * 9,
        "1x1 64->256": 64 * 256,
        "1x1 256->64": 64 * 256,
    }
    px = 120 * 200
    m.add("l1 1x1 64->64", "pwconv2d_cm", CAMS, pwc(64, 64, 2, False), macs["1x1 64->64"] * px)
    cps_cycles = cps({"cin": 64, "cout": 64, "h": h, "w": w, "act": 1})
    m.add("l1 3x3 64", "conv2d_cm_cps", 3 * CAMS, cps_cycles, macs["3x3 64"] * px)
    m.add(
        "l1 1x1 64->256 +res",
        "pwconv2d_cm",
        3 * CAMS,
        pwc(64, 256, 2, True),
        macs["1x1 64->256"] * px,
    )
    m.add(
        "l1 downsample 1x1 64->256",
        "pwconv2d_cm",
        CAMS,
        pwc(64, 256, 0, False),
        macs["1x1 64->256"] * px,
    )
    m.add(
        "l1 1x1 256->64", "pwconv2d_cm", 2 * CAMS, pwc(256, 64, 2, False), macs["1x1 256->64"] * px
    )
    m.add("l1 cm -> tm (512 ch)", "cm_tm_convert_bf", CAMS, convert_cycles(512, h, w, False))
    return 120, 200


def _backbone(m: Model) -> None:
    h, w = _stem_and_layer1(m)
    cin = 256
    for nb, wd, s0 in ((4, 128, 2), (6, 256, 2), (3, 512, 2)):
        for b in range(nb):
            s = s0 if b == 0 else 1
            ho, wo = Conv(wd, wd, h, w, 3, s, 1).out
            t = f"{wd} b{b}"
            m.conv(f"{t} 1x1 {cin}->{wd}", Conv(cin, wd, h, w, 1, 1, 0, act=1), CAMS)
            m.conv(f"{t} 3x3 s{s} {wd}", Conv(wd, wd, h, w, 3, s, 1, act=1), CAMS)
            if b == 0:
                m.conv(f"{t} downsample 1x1 s{s}", Conv(cin, 4 * wd, h, w, 1, s, 0), CAMS)
            m.conv(f"{t} 1x1 {wd}->{4 * wd} +res", Conv(wd, 4 * wd, ho, wo, 1, 1, 0, 1, 1), CAMS)
            h, w, cin = ho, wo, 4 * wd
    m.at(FPN)
    m.conv("FPN lateral 1x1 2048->256 @15x25", Conv(2048, D, h, w, 1, 1, 0), CAMS)
    m.conv("FPN 3x3 256->256 @15x25", Conv(D, D, h, w, 3, 1, 1), CAMS)
    m.gated_residual("+ cam / level embeddings (rows add)", CAMS, 375, D)


def _encoder_layer(m: Model, i: int) -> None:
    t = f"L{i}"
    sg = kernel_test("softmax", "softmax_groups_tm")
    m.at(TSA)
    m.gemm(f"{t} TSA value_proj prev+cur BEV 5000 tok", (5000, D, D), has_bias=True, cm_out=True)
    m.gemm(f"{t} TSA sampling_offsets 512->192(pad)", (BEV_Q, 2 * D, 192), has_bias=True)
    m.gemm(f"{t} TSA attention_weights 512->96(pad)", (BEV_Q, 2 * D, 96), has_bias=True)
    m.add(
        f"{t} TSA softmax over 8 / head", "softmax_groups_tm", 1, sg.expected_cycles(BEV_Q, 96, 12)
    )
    shape = dict(levels=2, points=4, ref_groups=1, h0=50, w0=50, h1=50, w1=50)
    m.deform(f"{t} TSA deformable (2 BEV frames x 4 points)", 1, BEV_Q, heads=8, **shape)
    m.gemm(f"{t} TSA out proj +res", (BEV_Q, D, D), has_bias=True, has_residual=True)
    m.ln(f"{t} LN", 1, BEV_Q, D)
    m.at(SCA)
    m.gemm(f"{t} SCA value_proj 6 cams x 375 tok", (CAMS * 375, D, D), has_bias=True, cm_out=True)
    m.add(
        f"{t} gather hit queries ({HIT} a camera)", "gather_rows", CAMS, gather_rows_cycles(HIT, D)
    )
    m.gemm(f"{t} SCA sampling_offsets 256->192(pad) x hit", (CAMS * HIT, D, 192), has_bias=True)
    m.gemm(f"{t} SCA attention_weights 256->96(pad) x hit", (CAMS * HIT, D, 96), has_bias=True)
    m.add(
        f"{t} SCA softmax over 8 / head",
        "softmax_groups_tm",
        1,
        sg.expected_cycles(CAMS * HIT, 96, 12),
    )
    sca = dict(levels=1, points=8, ref_groups=4, h0=15, w0=25)
    m.deform(f"{t} SCA deformable 15x25 (8 points, 4 z-anchors)", CAMS, HIT, heads=8, **sca)
    scatter = cdiv(CAMS * HIT, 15) * (4 + 15 * 5)
    m.add(
        f"{t} scatter-add hit outputs to BEV (host index lists)",
        "gather_rows scatter-add",
        1,
        scatter,
    )
    m.gated_residual(f"{t} divide by hit count", 1, BEV_Q, D)
    m.gemm(f"{t} SCA out proj +res", (BEV_Q, D, D), has_bias=True, has_residual=True)
    m.ln(f"{t} LN", 1, BEV_Q, D)
    m.at(FFN)
    m.gemm(f"{t} ffn1 relu", (BEV_Q, D, 512), has_bias=True, act_out=1)
    m.gemm(f"{t} ffn2 +res", (BEV_Q, 512, D), has_bias=True, has_residual=True)
    m.ln(f"{t} LN", 1, BEV_Q, D)


def _decoder_layer(m: Model, i: int) -> None:
    t, nq = f"D{i}", OBJ_Q
    sg = kernel_test("softmax", "softmax_groups_tm")
    m.at(DEC)
    m.gemm(f"{t} self q", (nq, D, D), has_bias=True)
    for nm in ("k K^T", "v V^T"):
        m.gemm(f"{t} self {nm}", (nq, D, D), has_bias=True, cm_out=True)
    m.attn(f"{t} self 8x32 {nq}x{nq}", Att(8, 32, nq, nq))
    m.gemm(f"{t} self out +res", (nq, D, D), has_bias=True, has_residual=True)
    m.ln(f"{t} LN x3", 3, nq, D)
    m.gemm(f"{t} cross value_proj BEV 2500 tok", (BEV_Q, D, D), has_bias=True, cm_out=True)
    m.gemm(f"{t} cross sampling_offsets 256->192(pad)", (nq, D, 192), has_bias=True)
    m.gemm(f"{t} cross attention_weights 256->96(pad)", (nq, D, 96), has_bias=True)
    m.add(f"{t} cross softmax", "softmax_groups_tm", 1, sg.expected_cycles(nq, 96, 12))
    shape = dict(levels=1, points=4, ref_groups=1, h0=50, w0=50)
    m.deform(f"{t} cross deformable BEV 50x50", 1, nq, heads=8, **shape)
    m.gemm(f"{t} cross out +res", (nq, D, D), has_bias=True, has_residual=True)
    m.gemm(f"{t} ffn1 relu", (nq, D, 512), has_bias=True, act_out=1)
    m.gemm(f"{t} ffn2 +res", (nq, 512, D), has_bias=True, has_residual=True)
    for branch, out in (("reg", 10), ("cls", 10)):
        m.gemm(f"{t} {branch} branch 2x (256->256 relu)", (nq, D, D), 2, has_bias=True, act_out=1)
        m.ln(f"{t} {branch} LN", 2, nq, D)
        m.gemm(f"{t} {branch} out 256->{out}", (nq, D, out), has_bias=True)
    m.add(f"{t} inverse_sigmoid ref refine [E: log]", "[E] row ops", 1, nq + 20, 0, " [E]")


def build() -> Model:
    m = Model(TITLE)
    _backbone(m)
    for i in range(3):
        _encoder_layer(m, i)
    m.at(DEC)
    m.gemm("query_pos / ref points (once)", (OBJ_Q, D, D), has_bias=True)
    m.gemm("  reference_points 256->3", (OBJ_Q, D, 3), has_bias=True)
    for i in range(6):
        _decoder_layer(m, i)
    m.add("top-k / box decode: HOST (NMS-free)", "HOST", 1, 0)
    return m
