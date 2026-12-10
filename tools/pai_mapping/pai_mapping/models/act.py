"""ACT (ALOHA / LeRobot ``ACTConfig``), 4 cameras 480x640, chunk 100, FP32, 1 GHz.

ResNet-18 (FrozenBN folded) on each camera, post-norm transformer d512 / 8 heads / FFN 3200,
4 encoder layers, 1 effective decoder layer (LeRobot: the original's 7 decoder layers collapse to
the first one, act issue 25; ``dec7`` shows the other reading), 100 queries, latent z = 0,
14 joints. Encoder sequence = 4 x 300 image tokens + latent + proprio = 1202.

Route: the stem as a conv on the router (host im2col is the old 4096-pixel ``gemm_tm`` path),
layer1 on ``conv2d_tm_c64b``, the rest on the ``conv2d_tm`` family; the transformer on ``gemm_tm``
(K and V transposed, the positional embedding seeded as the residual) and the attention pair.
"""

from __future__ import annotations

from pai_mapping.core import Att, Conv, Model, gated_residual_cycles, pool_cycles

ID = "act"
TITLE = "ACT (4 cameras 480x640, chunk 100)"
DOCS_M = 598.6
PORTED_M = 585.0
DOCS_NOTE = "router: the stem 7x7 s2 on conv2d_tm_c3 instead of the host-im2col gemm_tm path (-11.7 M), layers 3 and 4 on conv2d_tm_agg (-1.3 M), layer 2 split into relu / plain calls (same cycles); -13.6 M (-2.3%) in all"
VARIANTS = {"dec7": "7 decoder layers"}

CAMS, H, W = 4, 480, 640
D, NQ, FF, PROP, ADIM = 512, 100, 3200, 14, 14
VISION, ENCODER, DECODER = (
    "ResNet-18 (x4 cams)",
    "Transformer encoder",
    "Transformer decoder + head",
)


def _vision(m: Model) -> int:
    """The ResNet-18 trunk; returns the tokens a camera."""
    m.at(VISION)
    h1, w1 = H // 2, W // 2
    m.conv("stem 7x7 s2 3->64 +relu", Conv(3, 64, H, W, 7, 2, 3, act=1), CAMS)
    m.add("maxpool 3x3 s2 -> P64", "maxpool2d_tm", CAMS, pool_cycles(64, h1, w1))
    hp, wp = h1 // 2, w1 // 2
    m.conv("layer1 conv 3x3 64->64 +relu (x2)", Conv(64, 64, hp, wp, act=1), 2 * CAMS)
    m.conv("layer1 conv 3x3 64->64 (x2)", Conv(64, 64, hp, wp), 2 * CAMS)
    m.add(
        "layer1 add+relu (x2, P64 128 lanes)",
        "gated_residual_rows relu",
        2 * CAMS,
        gated_residual_cycles(hp * ((wp + 1) // 2), 128),
    )
    h, w, cin = hp, wp, 64
    for li, cout in ((2, 128), (3, 256), (4, 512)):
        ho, wo = (h + 2 - 3) // 2 + 1, (w + 2 - 3) // 2 + 1
        m.conv(
            f"layer{li}.0 conv1 3x3 s2 {cin}->{cout} +relu",
            Conv(cin, cout, h, w, 3, 2, 1, act=1),
            CAMS,
        )
        m.conv(f"layer{li}.0 downsample 1x1 s2", Conv(cin, cout, h, w, 1, 2, 0), CAMS)
        m.conv(
            f"layer{li} conv 3x3 {cout}->{cout} +relu (x2)",
            Conv(cout, cout, ho, wo, act=1),
            2 * CAMS,
        )
        m.conv(f"layer{li} conv 3x3 {cout}->{cout} (x1)", Conv(cout, cout, ho, wo), CAMS)
        m.add(
            f"layer{li} add+relu (x2)",
            "gated_residual_rows relu",
            2 * CAMS,
            gated_residual_cycles(ho * wo, cout),
        )
        h, w, cin = ho, wo, cout
    return h * w


def _encoder(m: Model, seq: int, tokens: int) -> None:
    m.at(ENCODER)
    m.gemm("input_proj 1x1 512->512 +b (4 cams batched)", (CAMS * tokens, 512, D))
    m.gemm("proprio proj 14->512 +b", (1, PROP, D), has_bias=True)
    n = 4
    m.gemm("enc layer: q_proj +b, seed = pos.Wq", (seq, D, D), n, has_bias=True, has_residual=True)
    m.gemm(
        "enc layer: k_proj K^T (cache seed)",
        (seq, D, D),
        n,
        cm_out=True,
        cache_write=True,
        cache_keys=seq,
    )
    m.gemm("enc layer: v_proj +b, V^T", (seq, D, D), n, cm_out=True, has_bias=True)
    m.attn(f"enc layer: 8x64, {seq}x{seq}", Att(8, 64, seq, seq), n)
    m.gemm("enc layer: out_proj +b +res", (seq, D, D), n, has_bias=True, has_residual=True)
    m.ln("enc layer: post-norm LayerNorm 1", n, seq, D)
    m.gemm("enc layer: FFN fc1 512->3200 +b relu", (seq, D, FF), n, has_bias=True, act_out=3)
    m.gemm(
        "enc layer: FFN fc2 3200->512 +b +res", (seq, FF, D), n, has_bias=True, has_residual=True
    )
    m.ln("enc layer: post-norm LayerNorm 2", n, seq, D)


def _decoder(m: Model, seq: int, layers: int) -> None:
    m.at(DECODER)
    q, n = NQ, layers
    m.gemm("dec layer: self q_proj, seed = qpos.Wq", (q, D, D), n, has_bias=True, has_residual=True)
    m.gemm("dec layer: self k_proj K^T", (q, D, D), n, cm_out=True, cache_write=True, cache_keys=q)
    m.gemm("dec layer: self v_proj +b, V^T", (q, D, D), n, cm_out=True, has_bias=True)
    m.attn(f"dec layer: self 8x64, {q}x{q}", Att(8, 64, q, q), n)
    m.gemm("dec layer: self out_proj +b +res", (q, D, D), n, has_bias=True, has_residual=True)
    m.ln("dec layer: LayerNorm 1", n, q, D)
    m.gemm(
        "dec layer: cross q_proj, seed = qpos.Wq", (q, D, D), n, has_bias=True, has_residual=True
    )
    m.gemm(
        "dec layer: cross k_proj over memory K^T",
        (seq, D, D),
        n,
        cm_out=True,
        cache_write=True,
        cache_keys=seq,
    )
    m.gemm(
        "dec layer: cross v_proj over memory +b, V^T", (seq, D, D), n, cm_out=True, has_bias=True
    )
    m.attn(f"dec layer: cross 8x64, {q}x{seq}", Att(8, 64, q, seq), n)
    m.gemm("dec layer: cross out_proj +b +res", (q, D, D), n, has_bias=True, has_residual=True)
    m.ln("dec layer: LayerNorm 2", n, q, D)
    m.gemm("dec layer: FFN fc1 512->3200 +b relu", (q, D, FF), n, has_bias=True, act_out=3)
    m.gemm("dec layer: FFN fc2 3200->512 +b +res", (q, FF, D), n, has_bias=True, has_residual=True)
    m.ln("dec layer: LayerNorm 3", n, q, D)
    m.ln("decoder final LayerNorm", 1, q, D)
    m.gemm("action head 512->14 +b", (q, D, ADIM), has_bias=True)


def _build(dec_layers: int) -> Model:
    m = Model(TITLE)
    tokens = _vision(m)
    seq = CAMS * tokens + 2
    _encoder(m, seq, tokens)
    _decoder(m, seq, dec_layers)
    return m


def build() -> Model:
    return _build(1)


def dec7() -> Model:
    return _build(7)
