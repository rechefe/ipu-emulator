"""RVT-2 (Goyal et al. 2024), one keyframe = both stages, FP32, 1 GHz. The host renderer is not counted.

Verified (NVlabs/RVT ``rvt2.yaml``, ``config.py``, ``mvt_single.py``): image 224, patch 14 (16 x 16 =
256 tokens a view), 3 virtual views, depth 8, attention dim 512, 8 heads x 64, GEGLU FF x4,
``self_cross_ver`` 1 (the first 4 layers per-view self-attention, the last 4 joint over 768 image +
77 language tokens), 10 channels a view, im_channels 64 (embedding 128 with proprio), ``cvx_up``,
72 rotation bins an axis; stage 2 is a separate network of the same shapes plus the feature / rotation
heads. [M]: the ConvexUpSample widths (net_mask 3x3 128 -> 256, 1x1 256 -> 14^2 x 9; net_out 3x3 128 ->
256, 1x1 -> 1), GroupNorm(4) after the patchify, the rotation-head MLP inputs.

Route: ``gemm_tm`` and the attention pair for the 768-token transformer, the convex-upsample convs on
the ``Conv`` router, the 9-tap convex softmax on ``softmax_groups_tm`` (G = 9, native). The layout
ops with no kernel (convex combine, depth-to-space, global max-pool, argmax, the feature gather) are
the [E] rows of the ``with_gaps`` variant, outside the default total.
"""

from __future__ import annotations

from pai_mapping.core import Att, Conv, Model, gn_cycles

ID = "rvt2"
TITLE = "RVT-2 keyframe (both stages)"
DOCS_M = 508.8
PORTED_M = 507.4
DOCS_NOTE = "router: the attention on the attn_*_tm pair where cheaper and the convex-upsample convs on the router (-1.4 M, -0.3%); the [E] gap rows (0.24 M) are the with_gaps variant"
VARIANTS = {"with_gaps": "adds the [E] layout ops with no kernel"}

IMG, PATCH, NV = 224, 14, 3
GR = IMG // PATCH
NP = GR * GR
D, HEADS, HD, DEPTH, IMC, EMB = 512, 8, 64, 8, 64, 128
CIN, NL, FF = 10, 77, 4
SUB = PATCH * PATCH


def _block(m: Model, t: int, calls: int, tag: str) -> None:
    m.ln(f"{tag} LN1", calls, t, D)
    m.gemm(f"{tag} q 512->512", (t, D, D), calls)
    m.gemm(f"{tag} k (K^T)", (t, D, D), calls, cm_out=True)
    m.gemm(f"{tag} v (V^T)", (t, D, D), calls, cm_out=True)
    m.attn(f"{tag} {HEADS}x{HD} {t}x{t}", Att(HEADS, HD, t, t), calls)
    m.gemm(f"{tag} out_proj +res", (t, D, D), calls, has_bias=True, has_residual=True)
    m.ln(f"{tag} LN2", calls, t, D)
    m.gemm(f"{tag} FF gate|up 512->4096 GEGLU", (t, D, 2 * FF * D), calls)
    m.gemm(
        f"{tag} FF down 2048->512 gated +res",
        (t, FF * D, D),
        calls,
        has_residual=True,
        gated=True,
        gate_act=2,
    )


def _stage(m: Model, name: str, second: bool) -> None:
    tok = NV * NP
    joint = tok + NL
    m.at(name)
    m.gemm("patchify 1960->64 +b (per view)", (NP, SUB * CIN, IMC), NV, has_bias=True)
    m.add("patch GN(4) + lrelu", "groupnorm_mish_tm", NV, gn_cycles(IMC, NP, 4))
    m.gemm("lang DenseBlock 512->128 (77 tok)", (NL, 512, EMB), has_bias=True)
    m.gemm(
        "fc_bef_attn 128->512 (+pos-emb & proprio as residual rows)",
        (tok, EMB, D),
        has_bias=True,
        has_residual=True,
    )
    m.gemm("fc_bef_attn lang 128->512", (NL, EMB, D), has_bias=True)
    _block(m, NP, NV * (DEPTH // 2), f"per-view self-attention x{DEPTH // 2}")
    _block(m, joint, DEPTH // 2, f"joint attention x{DEPTH // 2}")
    m.gemm("fc_aft_attn 512->128 (768 tok)", (tok, D, EMB), has_bias=True)
    m.conv("cvx net_mask 3x3 128->256 @16^2 x3 views", Conv(EMB, 2 * EMB, GR, GR, 3, act=1), NV)
    m.gemm(
        "cvx net_mask 1x1 256->1764 (196 subpix x 9 taps)",
        (NP, 2 * EMB, SUB * 9),
        NV,
        has_bias=True,
    )
    m.conv("cvx net_out 3x3 128->256", Conv(EMB, 2 * EMB, GR, GR, 3, act=1), NV)
    m.gemm("cvx net_out 1x1 256->1", (NP, 2 * EMB, 1), NV, has_bias=True)
    m.softmax_groups("convex softmax over 9 taps x 196 subpixels", 1, tok, SUB * 9, 9)
    if second:
        m.gemm("feat_fc 768->256", (1, NV * 256, 256), has_bias=True, act_out=1)
        m.gemm("feat_fc 256->128", (1, 256, 128), has_bias=True, act_out=1)
        m.gemm("feat_fc_ex_rot 128->4 (gripper 2 + collision 2)", (1, 128, 4), has_bias=True)
        for ax, ex in (("x", 0), ("y", 128), ("z", 256)):
            m.gemm(
                f"rot {ax}: MLP 768+{ex}->256", (1, NV * 256 + ex, 256), has_bias=True, act_out=1
            )
            m.gemm(f"rot {ax}: 256->128->72", (1, 256, 128 + 72), has_bias=True)


def _gaps(m: Model, second: bool) -> None:
    tok = NV * NP
    rows = [
        ("convex combine: 9 taps x 14 mask rows + 3x3 unfold shifts", 9 * tok * 14 + tok * 20),
        ("depth-to-space 3x(16x16x196) -> 3x224x224", 2 * NV * IMG * IMG // 128),
        ("global max-pool over 256 tokens x 128 ch per view", NV * NP + 200),
        ("heatmap argmax over 3x50176 px", NV * IMG * IMG // 128 * 4),
    ]
    if second:
        rows.append(("select_feat_from_hm: one-hot gather of the 128-d feature", NP * NV * 3 + 200))
    for name, cyc in rows:
        m.add(name + " [E]", "[E] no kernel", 1, cyc, 0, " [E]")


def build() -> Model:
    m = Model(TITLE)
    _stage(m, "stage 1 coarse", False)
    _stage(m, "stage 2 fine (+ rot / grip heads)", True)
    return m


def with_gaps() -> Model:
    m = build()
    m.at("gap cycles [E]")
    _gaps(m, False)
    _gaps(m, True)
    return m
