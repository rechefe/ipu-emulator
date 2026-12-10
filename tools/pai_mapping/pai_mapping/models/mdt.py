"""MDT (Reuss 2024, intuitive-robots/mdt_policy), one inference of 10 DDIM steps, FP32, 1 GHz. [M].

Config from the yaml: latent 512, 8 heads, 4 encoder + 6 decoder layers, adaLN conditioning, DDIM
10 steps, action window 10, two ResNet-18 cameras. Recalled, not in the fetched yaml: static
200 px / gripper 84 px, ResNet feature-map tokens (no pooling), FFN ratio 4 GELU, pre-norm, 9
adaLN modulations a decoder layer (self-attention with gate, cross, MLP), the encoder not
sigma-conditioned (run once, the decoder's cross K / V cached), goal = one CLIP token (host).

Route: ResNet stems and stages on the conv router (c64b at odd sizes included), attention on the
head-dim pair, adaLN as layernorm_rows with gamma / beta rows, K / V channel-major.
"""

from __future__ import annotations

from pai_mapping.core import Att, Conv, Model, gated_residual_cycles, pool_cycles

ID = "mdt"
TITLE = "MDT (2 cameras, 10 DDIM steps)"
DOCS_M = 42.2
PORTED_M = 41.9
DOCS_NOTE = "router improvement: the ResNet convolutions take the cheapest route (c64b at the odd 21x21 gripper layer 1, channel-major routes, conv2d_tm_agg), -0.9 M against the old script's 42.87 M; the docs 42.2 M sits between the two"

D, NH, HD, FF, NQ, STEPS, NE, ND = 512, 8, 64, 2048, 10, 10, 4, 6
IMGS = (("static", 200), ("gripper", 84))
ADIM, NMOD = 7, 9
V = "ResNet-18 x2 (static 200, gripper 84)"


def _vision(m: Model, name: str, size: int) -> int:
    h1 = Conv(3, 64, size, size, 7, 2, 3, act=1)
    hp = (h1.out[0] + 2 - 3) // 2 + 1
    m.conv(f"{name} stem 7x7 s2 3->64 relu", h1)
    m.add(f"{name} maxpool 3x3 s2", "maxpool2d_tm", 1, pool_cycles(64, h1.out[0], h1.out[0]))
    m.conv(f"{name} layer1 conv 3x3 64->64 relu (x2)", Conv(64, 64, hp, hp, act=1), 2)
    m.conv(f"{name} layer1 conv 3x3 64->64 (x2)", Conv(64, 64, hp, hp), 2)
    m.add(f"{name} layer1 add+relu (x2)", "gated_residual_rows relu", 2,
          gated_residual_cycles(hp * ((hp + 1) // 2), 128))  # fmt: skip
    h, cin = hp, 64
    for li, cout in ((2, 128), (3, 256), (4, 512)):
        c1 = Conv(cin, cout, h, h, 3, 2, 1, act=1)
        ho = c1.out[0]
        m.conv(f"{name} l{li}.0 conv1 3x3 s2 {cin}->{cout}", c1)
        m.conv(f"{name} l{li}.0 downsample 1x1 s2", Conv(cin, cout, h, h, 1, 2, 0))
        m.conv(
            f"{name} l{li} conv 3x3 {cout}->{cout} relu (x2)", Conv(cout, cout, ho, ho, act=1), 2
        )
        m.conv(f"{name} l{li} conv 3x3 {cout}->{cout}", Conv(cout, cout, ho, ho))
        m.add(
            f"{name} l{li} add+relu (x2)",
            "gated_residual_rows relu",
            2,
            gated_residual_cycles(ho * ho, cout),
        )
        h, cin = ho, cout
    return h * h


def build() -> Model:
    m = Model(TITLE)
    m.at(V)
    ntok = {name: _vision(m, name, size) for name, size in IMGS}
    s = sum(ntok.values()) + 2
    n = STEPS * ND
    m.at("Encoder (4 layers, once)")
    m.gemm(f"obs proj 512->512 on {s - 2} feature tokens", (s - 2, 512, D), has_bias=True)
    m.gemm("goal + proprio proj", (2, 512, D), has_bias=True)
    m.gemm("enc q +b", (s, D, D), NE, has_bias=True)
    m.gemm("enc k K^T", (s, D, D), NE, cm_out=True, cache_write=True, cache_keys=s)
    m.gemm("enc v V^T", (s, D, D), NE, has_bias=True, cm_out=True)
    m.attn(f"enc {s}x{s}", Att(NH, HD, s, s), NE)
    m.gemm("enc out_proj +res", (s, D, D), NE, has_bias=True, has_residual=True)
    m.ln("enc LN (x2/layer)", 2 * NE, s, D)
    m.gemm("enc FFN fc1 gelu", (s, D, FF), NE, has_bias=True, act_out=4)
    m.gemm("enc FFN fc2 +res", (s, FF, D), NE, has_bias=True, has_residual=True)
    m.at("Cross-KV cache (6 layers, once)")
    m.gemm(f"dec cross k proj over {s} obs tokens", (s, D, D), ND, has_bias=True, cm_out=True,
           cache_write=True, cache_keys=s)  # fmt: skip
    m.gemm(f"dec cross v proj over {s} obs tokens", (s, D, D), ND, has_bias=True, cm_out=True)
    m.at("Decoder step (6 layers x 10 DDIM steps)")
    m.gemm("sigma-emb MLP 512->512->512 (per step)", (1, D, D), 2 * STEPS, has_bias=True, act_out=4)
    m.gemm(f"adaLN mod 512->{NMOD * D} (1 token, per layer)", (1, D, NMOD * D), n, has_bias=True)
    m.ln("LN + modulate (shift/scale as gamma/beta rows) x3", 3 * n, NQ, D)
    m.gemm("self q", (NQ, D, D), n, has_bias=True)
    for c in "kv":
        m.gemm(f"self {c}", (NQ, D, D), n, has_bias=True, cm_out=True)
    m.attn(f"self {NQ}x{NQ}", Att(NH, HD, NQ, NQ), n)
    m.gemm("self out_proj +b", (NQ, D, D), n, has_bias=True)
    m.add(
        "gate*y + res (adaLN-Zero) x3", "gated_residual_rows", 3 * n, gated_residual_cycles(NQ, D)
    )
    m.gemm("cross q +b", (NQ, D, D), n, has_bias=True)
    m.attn(f"cross {NQ}x{s}", Att(NH, HD, NQ, s), n)
    m.gemm("cross out_proj +b", (NQ, D, D), n, has_bias=True)
    m.gemm("MLP fc1 gelu", (NQ, D, FF), n, has_bias=True, act_out=4)
    m.gemm("MLP fc2 +b", (NQ, FF, D), n, has_bias=True)
    m.ln("final LN+mod", STEPS, NQ, D)
    m.gemm("action head 512->7", (NQ, D, ADIM), STEPS, has_bias=True)
    return m
