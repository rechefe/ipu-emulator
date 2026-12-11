"""NVIDIA Cosmos Tokenizer CV8x8x8, continuous video, ENCODER only, FP32, 1 GHz. [M].

A clip of 17 frames at 256x256 RGB -> latent 16 ch x 3 frames x 32 x 32. The released
continuous-video config is the FACTORIZED encoder with ``num_groups=1`` (NVIDIA/Cosmos-Tokenizer
``configs.py``, ``EncoderFactorized``; the paper's "spatio-temporal factorized 3D convolution"
and LayerNorm-like norms): Patcher3D Haar (two levels, causal first frame) 3 -> 192 ch at
5 frames 64x64; conv_in = CausalConv3d (1x3x3) 192 -> 128 then (3x1x1) 128 -> 128; level 0
(128 -> 256) 2 resnet blocks + hybrid downsample; level 1 (256 -> 512), level 2 (512); each
resnet block is GroupNorm(1) + swish, conv (1x3x3) then conv (3x1x1), twice, with a 1x1x1
shortcut when the width changes; mid: resnet block, spatial self-attention (one head, d 512,
1024 tokens a frame), causal temporal attention over the 3 frames a pixel, resnet block;
conv_out (1x3x3) 512 -> 16 then (3x1x1) 16 -> 16. The temporal convs pad causally by repeating
the first frame, so every frame has 3 real taps.

Route: a (1x3x3) conv is a 2-D 3x3 conv per frame; a (3x1x1) conv is 3 taps a frame of 1x1
convs chained with the residual accumulate, each on the conv router; GroupNorm(1) + swish
on groupnorm_mish_tm; the mid attentions on attn_scores_dot / attn_v_dot and
attn_scores_frames / attn_v_frames; the Haar patcher folded into conv_in's weights
(the host sends space-to-depth tokens, 0 on chip).
"""

from __future__ import annotations

from pai_mapping.core import Conv, Model, cycles_of, kernel_test, load

ID = "cosmos_cv8x8x8"
TITLE = "Cosmos Tokenizer CV8x8x8 encoder, 17 frames 256x256"

PATCH, EN0, DOWN, EN1, EN2, MID, OUT = (
    "Haar patcher",
    "conv_in + level 0 (128->256 @64x64)",
    "Downsample (hybrid s2)",
    "Level 1 (256->512 @32x32)",
    "Level 2 (512 @32x32)",
    "Mid (res + spatial attn + temporal attn + res)",
    "Out (GN + conv_out + quant)",
)


def _conv3(m: Model, name: str, cin: int, cout: int, size: tuple[int, int, int]) -> None:
    """Factorized causal conv: (1x3x3) cin -> cout, then (3x1x1) cout -> cout."""
    _spatial(m, name, cin, cout, size)
    _temporal(m, name, cout, cout, size)


def _spatial(m: Model, name: str, cin: int, cout: int, size: tuple[int, int, int]) -> None:
    """(1x3x3): a 3x3 conv on every frame."""
    h, w, frames = size
    m.conv(f"{name} (1x3x3)", Conv(cin, cout, h, w, 3, 1, 1), frames)


def _temporal(m: Model, name: str, cin: int, cout: int, size: tuple[int, int, int]) -> None:
    """(3x1x1): 3 taps a frame (the first frame repeated for the causal pad), chained on the residual."""
    h, w, frames = size
    m.conv(f"{name} (3x1x1, first tap)", Conv(cin, cout, h, w, 1, 1, 0), frames)
    chained = Conv(cin, cout, h, w, 1, 1, 0, res=1)
    m.conv(f"{name} (3x1x1, chained taps)", chained, 2 * frames)


def _resnet(m: Model, tag: str, cin: int, cout: int, size: tuple[int, int, int]) -> None:
    h, w, frames = size
    px = h * w
    m.groupnorm(f"{tag} GN(1)+swish {cin} ch x {frames} fr", cin, frames * px, groups=1)
    _spatial(m, f"{tag} conv {cin}->{cout}", cin, cout, size)
    _temporal(m, f"{tag} conv {cin}->{cout}", cout, cout, size)
    m.groupnorm(f"{tag} GN(1)+swish {cout} ch x {frames} fr", cout, frames * px, groups=1)
    _spatial(m, f"{tag} conv {cout}->{cout}", cout, cout, size)
    _temporal(m, f"{tag} conv {cout}->{cout}", cout, cout, size)
    if cin != cout:
        m.conv(f"{tag} shortcut 1x1x1 {cin}->{cout}", Conv(cin, cout, h, w, 1, 1, 0), frames)
    m.gated_residual(f"{tag} skip add", frames, px, cout)


def _levels(m: Model) -> tuple[int, int, int]:
    """conv_in, level 0, hybrid downsample, levels 1-2; returns (frames, h, tokens)."""
    t1, h = 5, 64
    m.at(PATCH).add(
        "Haar folded into conv_in's weights (host sends space-to-depth tokens)", "folded", 1, 0
    )
    m.at(EN0)
    _conv3(m, "conv_in 192->128", 192, 128, (h, h, t1))
    _resnet(m, "L0 r0", 128, 256, (h, h, t1))
    _resnet(m, "L0 r1", 256, 256, (h, h, t1))
    t2, h2 = 3, h // 2
    m.at(DOWN)
    m.conv(f"spatial conv 3x3 s2 256->256 @{h}->{h2}", Conv(256, 256, h, h, 3, 2, 1), t1)
    m.gated_residual("spatial avg-pool path + blend", t1, h2 * h2, 256)
    m.conv("temporal conv k3 s2 taps (7 taps)", Conv(256, 256, h2, h2, 1, 1, 0), 1 + 3 * (t2 - 1))
    m.gated_residual("temporal avg path + blend", t2, h2 * h2, 256)
    for st, tag, cin, cout in ((EN1, "L1 r0", 256, 512), (EN1, "L1 r1", 512, 512)):
        m.at(st)
        _resnet(m, tag, cin, cout, (h2, h2, t2))
    for tag in ("L2 r0", "L2 r1"):
        m.at(EN2)
        _resnet(m, tag, 512, 512, (h2, h2, t2))
    return t2, h2, t2 * h2 * h2


def _mid(m: Model, frames: int, h: int, tokens: int) -> None:
    """Mid block: spatial attention (dot orientation), temporal attention over the frames."""
    c, px = 512, h * h
    m.at(MID)
    _resnet(m, "mid r0", c, c, (h, h, frames))
    m.groupnorm("attn GN(1)", c, tokens, groups=1)
    for nm in ("q", "k", "v"):
        m.gemm(f"spatial attn {nm} 1x1x1", (tokens, c, c), has_bias=True)
    sd = load("attention/attn_scores_dot/test_attn_scores_dot.py")
    vd = load("attention/attn_v_dot/test_attn_v_dot.py")
    sm = cycles_of("attention", "attn_softmax_tm")
    macs = px * px * c
    m.add(
        "spatial attn scores (1 head d512, dot)",
        "attn_scores_dot",
        frames,
        sd.expected_cycles(px, px),
        macs,
    )
    m.add("spatial attn softmax", "attn_softmax_tm", frames, sm(1, px, px))
    m.add("spatial attn P.V (dot)", "attn_v_dot", frames, vd.expected_cycles(c, px, px), macs)
    m.gemm("spatial attn proj +res", (tokens, c, c), has_bias=True, has_residual=True)
    m.groupnorm("tattn GN(1)", c, tokens, groups=1)
    for nm in ("q", "k", "v"):
        m.gemm(f"temporal attn {nm} 1x1x1", (tokens, c, c), has_bias=True)
    _temporal_attention(m, frames, px)
    m.gemm("temporal attn proj +res", (tokens, c, c), has_bias=True, has_residual=True)
    _resnet(m, "mid r1", c, c, (h, h, frames))


def _temporal_attention(m: Model, frames: int, px: int) -> None:
    sf = kernel_test("attention", "attn_scores_frames").expected_cycles
    vf = kernel_test("attention", "attn_v_frames").expected_cycles
    sg = kernel_test("softmax", "softmax_groups_tm").expected_cycles
    pairs = frames * (frames + 1) // 2
    macs = pairs * px * 512
    m.add("temporal causal attn scores", "attn_scores_frames", 1, sf(frames, px), macs)
    m.add(
        "temporal causal attn softmax (group 4)",
        "softmax_groups_tm",
        1,
        sg(frames * px // 32, 128, 4),
    )
    m.add("temporal causal attn P.V", "attn_v_frames", 1, vf(frames, px), macs)


def build() -> Model:
    m = Model(TITLE)
    frames, h, tokens = _levels(m)
    _mid(m, frames, h, tokens)
    m.at(OUT)
    m.groupnorm("norm_out GN(1)+swish", 512, tokens, groups=1)
    _spatial(m, "conv_out 512->16", 512, 16, (h, h, frames))
    _temporal(m, "conv_out 16->16", 16, 16, (h, h, frames))
    m.gemm("quant_conv 1x1x1 16->16", (tokens, 16, 16), has_bias=True)
    return m
