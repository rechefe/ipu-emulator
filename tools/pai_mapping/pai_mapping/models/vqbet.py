"""VQ-BeT (LeRobot defaults), one 84 px camera, GPT d512 x 8 layers x 17 tokens, FP32, 1 GHz. [M].

LeRobot ``VQBeTConfig`` defaults (``configuration_vqbet.py`` / ``modeling_vqbet.py``): ResNet-18
(BN / GN folded) + spatial softmax over 32 keypoints, GPT d512, 8 heads (head dim 64), 8 layers,
MLP x4 GELU, causal, 5 observation steps and ``n_action_pred_token`` = 3 (the PushT / paper
preset uses 7). With one camera each observation step is an rgb token, a state token and an
action token, so the sequence is 5 x 3 + (n_action_pred_token - 1) = 17 tokens; action chunk 5; residual VQ 2 groups x 16 codes (dim 256),
decoder MLP 256 -> 128 -> 128 -> 10; bin head 512 -> 1024 -> 32, offset head 512 -> 1024 -> 320.
One new frame a step (the past frames' features are cached). Sampling the two codes is on the
host; the nearest-code encode path (training) is not part of the deploy step.

Route: ResNet-18 on the ``Conv`` router, the GPT on ``gemm_tm`` and the causal ``_hd`` attention pair.
[E] the spatial softmax over the 9 pixels of the last map (300 cycles) and the offset select.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    gated_residual_cycles,
    kernel_test,
    pool_cycles,
)

ID = "vqbet"
TITLE = "VQ-BeT (84 px ResNet-18 + GPT d512 x 8 x 17 tokens)"

D, NH, HD, FF, NL = 512, 8, 64, 2048, 8
TO, TQ = 5, 3
T = 3 * TO + TQ - 1
H = 84
VISION, GPT, EMBED, DECODE = (
    "ResNet-18 (1 new frame/step)",
    "GPT 8 layers (T=17)",
    "Embed + heads",
    "RVQ decode + action decoder",
)


def resnet18(m: Model, tag: str, size: int, stem_cin: int = 3) -> int:
    """The ResNet-18 trunk on the router; returns the last map's side."""
    h1 = (size + 6 - 7) // 2 + 1
    hp = (h1 + 2 - 3) // 2 + 1
    m.conv(f"{tag} stem 7x7 s2", Conv(stem_cin, 64, size, size, 7, 2, 3, act=1))
    m.add(f"{tag} maxpool 3x3 s2", "maxpool2d_tm", 1, pool_cycles(64, h1, h1))
    for i in range(4):
        m.conv(f"{tag} l1 3x3 64 #{i}", Conv(64, 64, hp, hp, act=1 if i % 2 == 0 else 0, res=i % 2))
    h, cin = hp, 64
    for cout in (128, 256, 512):
        ho = (h + 2 - 3) // 2 + 1
        m.conv(f"{tag} {cout} b0 conv1 s2", Conv(cin, cout, h, h, 3, 2, 1, act=1))
        m.conv(f"{tag} {cout} ds 1x1 s2", Conv(cin, cout, h, h, 1, 2, 0))
        m.conv(f"{tag} {cout} b0 conv2", Conv(cout, cout, ho, ho, res=1))
        m.conv(f"{tag} {cout} b1 convs x2", Conv(cout, cout, ho, ho, act=1), 2)
        m.add(
            f"{tag} {cout} add+relu x2",
            "gated_residual_rows relu",
            2,
            gated_residual_cycles(ho * ho, cout),
        )
        h, cin = ho, cout
    return h


def build() -> Model:
    m = Model(TITLE)
    gemm = kernel_test("linear", "gemm_tm")
    m.at(VISION)
    h = resnet18(m, "cam", H)
    m.conv("spatial-softmax keypoint 1x1 512->32", Conv(512, 32, h, h, 1, pad=0))
    m.add("spatial softmax + expected xy over 9 px x 32 kp [E]", "[E] no kernel", 1, 300, 0, " [E]")
    m.at(EMBED)
    m.gemm("keypoints 64 -> 512 obs token", (1, 64, D), has_bias=True)
    m.gemm("state/other token embed 8->512 x(5 hist)", (TO, 8, D), has_bias=True)
    m.at(GPT)
    for name in ("q", "k K^T", "v V^T"):
        kw = {"cm_out": True} if name != "q" else {}
        m.gemm(name, (T, D, D), NL, has_bias=True, **kw)
    m.attn(f"causal {NH}x{HD} {T}x{T}", Att(NH, HD, T, T, masked=True), NL)
    m.gemm("out_proj +res", (T, D, D), NL, has_bias=True, has_residual=True)
    m.ln("LN x2", 2 * NL + 1, T, D)
    m.gemm("fc1 gelu", (T, D, FF), NL, has_bias=True, act_out=4)
    m.gemm("fc2 +res", (T, FF, D), NL, has_bias=True, has_residual=True)
    m.at(EMBED)
    m.gemm("bin head 512->1024 gelu", (TQ, D, 1024), has_bias=True, act_out=4)
    m.gemm("bin head 1024->32 (2 groups x 16)", (TQ, 1024, 32), has_bias=True)
    m.gemm("offset head 512->1024", (TQ, D, 1024), has_bias=True, act_out=4)
    m.gemm("offset head 1024->(2*5*32)", (TQ, 1024, 320), has_bias=True)
    m.at(DECODE)
    m.add("categorical sample of 2 codes (host RNG / argmax)", "HOST", 1, 0, 0)
    lookup = (
        5 + (3 + 2) + gemm.expected_cycles(gemm._params(tokens=1, in_features=16, out_features=256))
    )
    m.add(
        "code row lookup (one-hot x table 16 x 256, x2 groups)",
        "onehot_gather + gemm_tm",
        2,
        lookup,
        16 * 256,
    )
    m.gemm("decoder 256->128", (1, 256, 128), has_bias=True, act_out=3)
    m.gemm("decoder 128->128", (1, 128, 128), has_bias=True, act_out=3)
    m.gemm("decoder 128->10", (1, 128, 10), has_bias=True)
    m.add("offset select (1 of 16x2 codes) + add [E]", "[E] host / elementwise", 1, 20, 0, " [E]")
    return m
