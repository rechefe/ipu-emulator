"""BAKU per control step, 2 cameras 128x128, FP32, 1 GHz. [M].

Recalled from the paper and repo: a separate ResNet-18 per camera (third-person + wrist) with
BatchNorm replaced by GroupNorm (16 channels a group) and FiLM on the language embedding (per-task
constants fold into the GroupNorm affine: free per step), global average pool + linear 512 -> 256
per camera, proprio token; GPT observation trunk 8 layers, d256, 4 heads x 64, MLP 1024 GELU, causal,
history 5 steps x (2 image + 1 proprio + 1 action token) + 1 language token = 21 tokens (past image
tokens are cached: only the current frame is encoded); deterministic MLP head 256 -> 1024 -> 1024 ->
10 steps x 7. An action chunk of 10 is executed per inference (control 20 Hz, LIBERO).

Route: the encoder convs on the ``Conv`` router, every GroupNorm on groupnorm_mish_tm (the
formula of the kernel at 1, 2 and 4 tiles), the trunk on ``gemm_tm`` and the causal ``_hd`` pair.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    cycles_of,
    gated_residual_cycles,
    pool_cycles,
)

ID = "baku"
TITLE = "BAKU (2 cameras 128x128, one control step)"
DOCS_M = 9.92
PORTED_M = 9.88
DOCS_NOTE = "router: the 128 to 512 channel ResNet-18 convs on conv2d_tm_agg (-30 k), the causal trunk attention on the attn_*_tm pair (-5 k); -34 k (-0.3%) in all"
VARIANTS = {"metaworld84": "MetaWorld 84x84 cameras"}

NCAM = 2
ENC, TRUNK, HEADS = (
    "ResNet-18 x2 cameras (current frame)",
    "Transformer trunk 8L x 21 tok",
    "Heads",
)


def _gn1(rows: int, groups: int) -> int:
    """One-tile groupnorm_mish_tm (rows >= 2)."""
    return 48 + 4 * rows + 7 * groups


def _encoder(m: Model, crop: int) -> None:
    m.at(ENC)
    h1 = (crop + 6 - 7) // 2 + 1
    hp = (h1 + 2 - 3) // 2 + 1
    w2 = (hp + 1) // 2
    m.conv("stem 7x7 s2 3->64 (no act, GN follows)", Conv(3, 64, crop, crop, 7, 2, 3), NCAM)
    m.add("stem GN(4)+relu", "groupnorm_mish_tm relu", NCAM, _gn1(h1 * h1, 4))
    m.add("maxpool 3x3 s2 -> P64", "maxpool2d_tm", NCAM, pool_cycles(64, h1, h1))
    m.conv("layer1 conv 3x3 64->64 x4", Conv(64, 64, hp, hp), 4 * NCAM)
    odd = (hp % 2) * (2 * hp + 5)
    m.add("layer1 GN x4 (P64)", "groupnorm_mish_tm w64", 4 * NCAM, _gn1(hp * w2, 4) + odd)
    m.add(
        "layer1 add+relu x2",
        "gated_residual_rows relu P64",
        2 * NCAM,
        gated_residual_cycles(hp * w2, 128),
    )
    h, cin = hp, 64
    for cout in (128, 256, 512):
        ho = (h + 2 - 3) // 2 + 1
        m.conv(f"l{cout} conv1 3x3 s2 {cin}->{cout}", Conv(cin, cout, h, h, 3, 2, 1), NCAM)
        m.conv(f"l{cout} downsample 1x1 s2", Conv(cin, cout, h, h, 1, 2, 0), NCAM)
        m.conv(f"l{cout} conv 3x3 {cout} x3", Conv(cout, cout, ho, ho), 3 * NCAM)
        m.groupnorm(f"l{cout} GN x5", cout, ho * ho, 5 * NCAM, groups=cout // 16)
        m.add(
            f"l{cout} add+relu x2",
            "gated_residual_rows relu",
            2 * NCAM,
            gated_residual_cycles(ho * ho, cout),
        )
        h, cin = ho, cout
    pool = cycles_of("pooling", "global_avgpool_tm")(h * h, 512)
    m.add("global avg pool", "global_avgpool_tm", NCAM, pool, h * h * 512)
    m.gemm("feature proj 512->256", (1, 512, 256), NCAM, has_bias=True)
    m.gemm("proprio MLP 9->256", (1, 16, 256), has_bias=True)


def _trunk(m: Model) -> None:
    tokens, d, layers = 21, 256, 8
    m.at(TRUNK)
    m.ln("LN x2 / layer + final", 2 * layers + 1, tokens, d)
    for name in ("q", "k K^T", "v V^T"):
        kw = {"cm_out": True} if name != "q" else {}
        m.gemm(f"{name} (x8)", (tokens, d, d), layers, has_bias=True, **kw)
    m.attn(f"causal 4x64 {tokens}x{tokens}", Att(4, 64, tokens, tokens, masked=True), layers)
    m.gemm("out_proj +res", (tokens, d, d), layers, has_bias=True, has_residual=True)
    m.gemm("fc1 gelu", (tokens, d, 1024), layers, has_bias=True, act_out=4)
    m.gemm("fc2 +res", (tokens, 1024, d), layers, has_bias=True, has_residual=True)
    m.at(HEADS)
    m.gemm("action head 256->1024 relu", (1, d, 1024), has_bias=True, act_out=1)
    m.gemm("action head 1024->1024 relu", (1, 1024, 1024), has_bias=True, act_out=1)
    m.gemm("action head 1024->70", (1, 1024, 70), has_bias=True)


def _build(crop: int) -> Model:
    m = Model(f"{TITLE} at {crop}x{crop}")
    _encoder(m, crop)
    _trunk(m)
    return m


def build() -> Model:
    return _build(128)


def metaworld84() -> Model:
    return _build(84)
