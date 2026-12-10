"""HPT-Large (liruiw/HPT, 50.5M trunk), 2 cameras, 7 proprio scalars, FP32, 1 GHz. [M].

Config verified from the repo's config.yaml and models; the Large dimensions are inferred from the
50.5M parameter count: trunk d 512, 16 blocks, 8 heads of 64, MLP x4, pre-LN, erf-GELU,
``nn.MultiheadAttention(add_bias_kv=True)`` (keys = tokens + 1), mean pooling. Stems: ResNet-18
(224 x 224 -> 7 x 7 x 512 = 49 tokens a camera) -> MLP 512-128-512 (SiLU) -> cross-attention of 16
learned latents; proprio: one token a scalar -> MLP 1-128-512 -> cross-attention to 16 latents;
head MLP 512-256-128-56 (SiLU, LN, tanh), 8 x 7 actions.

Route: the ResNet stem as a host im2col GEMM (4096 pixels a call), layer 1 on conv2d_tm_c64b,
the other convolutions on the conv router, attention on the head-dim pair (49-key cross-attention
is key-lane-fill bound), K / V channel-major, `act_out` tanh fused into the last head GEMM. The
to_q over the learned latents is input-independent and folded on the host (not costed).
"""

from __future__ import annotations

from pai_mapping.core import Att, Conv, Model, cycles_of, gated_residual_cycles, pool_cycles

ID = "hpt"
TITLE = "HPT-Large (2 cameras, 7 proprio scalars)"
DOCS_M = 43.0
PORTED_M = 42.9
DOCS_NOTE = "router improvement: the stage 2-4 3x3 convolutions and layer 1 take the cheapest route (channel-major s1 / s2 routes, conv2d_tm_agg), and the head-dim-64 attentions take attn_*_tm where cheaper (-0.13 M)"

CAMS, PROP, IMG = 2, 7, 224
D, NH, HD, NB, NLAT, MLPR, ADIM = 512, 8, 64, 16, 16, 4, 8 * 7
_BR = dict(has_bias=True, has_residual=True)


def _vision(m: Model) -> int:
    h1 = IMG // 2
    m.at(f"ResNet-18 224 (x{CAMS} cams)")
    m.gemm("stem 7x7 s2 3->64 +b relu, host im2col, 4096-px calls", (h1 * h1, 147, 64), CAMS,
           act_out=3, has_bias=True)  # fmt: skip
    m.add(
        "maxpool 3x3 s2 -> P64 (relu fused in the stem)",
        "maxpool2d_tm",
        CAMS,
        pool_cycles(64, h1, h1),
    )
    hp = h1 // 2
    m.conv("layer1 conv 3x3 64->64 relu (x2)", Conv(64, 64, hp, hp, act=1), 2 * CAMS)
    m.conv("layer1 conv 3x3 64->64 (x2)", Conv(64, 64, hp, hp), 2 * CAMS)
    m.add("layer1 add+relu (x2, P64 128 lanes)", "gated_residual_rows relu", 2 * CAMS,
          gated_residual_cycles(hp * ((hp + 1) // 2), 128))  # fmt: skip
    h, cin = hp, 64
    for li, cout in ((2, 128), (3, 256), (4, 512)):
        c1 = Conv(cin, cout, h, h, 3, 2, 1, act=1)
        ho = c1.out[0]
        m.conv(f"layer{li}.0 conv1 3x3 s2 {cin}->{cout} +relu", c1, CAMS)
        m.conv(f"layer{li}.0 downsample 1x1 s2", Conv(cin, cout, h, h, 1, 2, 0), CAMS)
        m.conv(
            f"layer{li} conv 3x3 {cout}->{cout} relu (x2)",
            Conv(cout, cout, ho, ho, act=1),
            2 * CAMS,
        )
        m.conv(f"layer{li} conv 3x3 {cout}->{cout}", Conv(cout, cout, ho, ho), CAMS)
        m.add(f"layer{li} add+relu (x2)", "gated_residual_rows relu", 2 * CAMS,
              gated_residual_cycles(ho * ho, cout))  # fmt: skip
        h, cin = ho, cout
    return h * h


def _stem(m: Model, stage: str, tag: str, nin: int, kin: int) -> None:
    m.at(stage)
    kin = max(kin, 2)
    m.gemm(
        f"{tag} MLP {kin}->128 +b SiLU ({nin} tokens)", (nin, kin, 128), has_bias=True, act_out=1
    )
    m.gemm(f"{tag} MLP 128->512 +b, seed = sinusoid pos-emb (host const)", (nin, 128, D), **_BR)
    for c in "KV":
        m.gemm(f"{tag} to_{c.lower()} {c}^T (no bias)", (nin, D, D), cm_out=True)
    m.attn(f"{tag} 8x64 cross, 16x{nin}", Att(NH, HD, NLAT, nin))
    m.gemm(f"{tag} to_out 512->512 +b, seed = trunk pos-emb row (host const)", (NLAT, D, D), **_BR)


def _trunk(m: Model) -> None:
    n, lq = NB, 2 * NLAT
    lk = lq + 1
    m.at("Trunk 16 x d512")
    m.ln("block: LayerNorm 1", n, lq, D)
    m.gemm("block: q_proj +b", (lq, D, D), n, has_bias=True)
    m.gemm(
        "block: k_proj K^T (bias dropped; bias_k column host-written once)",
        (lq, D, D),
        n,
        cm_out=True,
    )
    m.gemm(
        "block: v_proj V^T (bias folded into out_proj; bias_v column host)",
        (lq, D, D),
        n,
        cm_out=True,
    )
    m.attn(f"block: 8x64, {lq}x{lk}", Att(NH, HD, lq, lk), n)
    m.gemm("block: out_proj +b(+V bias) +res", (lq, D, D), n, **_BR)
    m.ln("block: LayerNorm 2", n, lq, D)
    m.gemm("block: fc1 512->2048 +b gelu(erf)", (lq, D, MLPR * D), n, has_bias=True, act_out=4)
    m.gemm("block: fc2 2048->512 +b +res", (lq, MLPR * D, D), n, **_BR)


def _head(m: Model) -> None:
    lq = 2 * NLAT
    m.at("Pool + MLP head")
    cyc = cycles_of("pooling", "global_avgpool_tm")(lq, D)
    m.add(f"mean over {lq} tokens (global_avgpool_tm)", "global_avgpool_tm", 1, cyc)
    m.gemm("fc 512->256 +b SiLU", (1, D, 256), has_bias=True, act_out=1)
    m.gemm("fc 256->128 +b", (1, 256, 128), has_bias=True)
    m.ln("LayerNorm 128", 1, 1, 128)
    m.gemm(f"fc 128->{ADIM} +b tanh (act_out 7 fused; SiLU after LN: unfused, host/idle)",
           (1, 128, ADIM), has_bias=True, act_out=7)  # fmt: skip


def build() -> Model:
    m = Model(TITLE)
    nt = _vision(m)
    _stem(m, "Image stem", "img", CAMS * nt, 512)
    _stem(m, "Proprio stem", "state", PROP, 1)
    _trunk(m)
    _head(m)
    return m
