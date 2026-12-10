"""3D Diffuser Actor, 4 cameras 256x256 RGB-D, 100 DDPM steps, FP32, 1 GHz. [M].

Only the outline is verified (README: CLIP text instructions on the host, a 3D scene from depth,
3D relative attention with rotary positions, diffusion of the end-effector translation and rotation
with an optional gripper history). The rest is recalled: CLIP RN50 trunk to res3 (stride 8, 32x32x512
a camera; the bottleneck stride sits in the 3x3 conv), FPN lateral 1x1 512 -> 120 + 3x3 120 -> 120,
farthest-point subsampling (host) to 820 context tokens, embedding 120, 8 heads (head dim 15 padded
to 16 lanes), denoiser with 4 query tokens (1 noisy keypose + 3 gripper-history), 6 relative
cross-attention layers to the scene, 2 to language (16 CLIP tokens), 4 self-attention layers, FFN
120 -> 480 -> 120; the rotary tables are host-computed.

Route: the trunk on the ``Conv`` router (the 1x1 256 -> 64 / 128 convs on conv1x1_tm_c64), the
32-channel stem pair on conv2d_cm_smallcout when that beats the tm pair plus its converts; the
denoiser (four-token GEMMs, K / V of the scene computed once) on ``gemm_tm`` and the ``_hd`` pair.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    convert_cycles,
    gated_residual_cycles,
    gather_rows_cycles,
    kernel_test,
    pool_cycles,
    rope_cycles,
)

ID = "diffuser_actor_3d"
TITLE = "3D Diffuser Actor (4 cameras, 100 DDPM steps)"
DOCS_M = 111.2
PORTED_M = 110.3
DOCS_NOTE = "router: the 512-channel ResNet-50 convs on conv2d_tm_agg and the 1x1 convs of layer 2 on the cm pointwise route (-0.9 M, -0.8%)"

D, NH, HDP, NQ, STEPS = 120, 8, 16, 4, 100
NCAM, IMG, NCTX, NLANG = 4, 256, 820, 16
NSC, NLG, NSE, FFH = 6, 2, 4, 480
TRUNK, FPN, CTX, DENOISER = (
    "CLIP RN50 trunk x4 cams (to res3)",
    "FPN + context build",
    "Cross K/V + rope K (once)",
    "Denoiser x100 steps",
)


def _stem_pair(m: Model) -> None:
    """The 32 -> 32 and 32 -> 64 convs at 128x128: the tm router, or the cm small-cout pair."""
    tm = Model()
    tm.conv("stem conv3x3 32->32 @128", Conv(32, 32, 128, 128, act=1), NCAM)
    tm.conv("stem conv3x3 32->64 @128", Conv(32, 64, 128, 128, act=1), NCAM)
    smallcout = kernel_test("convolutions", "conv2d_cm_smallcout").expected_cycles
    cm = [
        smallcout({"cin": 32, "cout": 32, "h": 128, "w": 128, "k": 3, "acc": False, "extra": 0}),
        smallcout({"cin": 32, "cout": 64, "h": 128, "w": 128, "k": 3, "acc": False, "extra": 0}),
    ]
    cv_in, cv_out = convert_cycles(32, 128, 128, True), convert_cycles(64, 128, 128, False)
    if sum(cm) + cv_in + cv_out < sum(r.total for r in tm.rows) // NCAM:
        macs = 32 * 9 * 128 * 128
        m.add("tm->cm convert 32 ch @128", "cm_tm_convert_bf", NCAM, cv_in)
        m.add("stem conv3x3 32->32 @128 (cm)", "conv2d_cm_smallcout", NCAM, cm[0], 32 * macs)
        m.add("stem conv3x3 32->64 @128 (cm)", "conv2d_cm_smallcout", NCAM, cm[1], 64 * macs)
        m.add("cm->tm convert 64 ch @128", "cm_tm_convert_bf", NCAM, cv_out)
    else:
        m.extend(tm)


def _bottleneck(m: Model, tag: str, cin: int, w: int, geo: tuple[int, int, bool]) -> int:
    h, stride, ds = geo
    ho = (h + 2 - 3) // stride + 1
    m.conv(f"{tag} 1x1 {cin}->{w} @{h}", Conv(cin, w, h, h, 1, 1, 0, act=1), NCAM)
    m.conv(f"{tag} 3x3 {w}->{w} s{stride} @{h}", Conv(w, w, h, h, 3, stride, 1, act=1), NCAM)
    m.conv(f"{tag} 1x1 {w}->{4 * w} @{ho}", Conv(w, 4 * w, ho, ho, 1, 1, 0, res=1), NCAM)
    if ds:
        m.conv(f"{tag} ds 1x1 {cin}->{4 * w} s{stride}", Conv(cin, 4 * w, h, h, 1, stride, 0), NCAM)
    return ho


def _trunk(m: Model) -> None:
    m.at(TRUNK)
    m.conv("stem conv3x3 s2 3->32 @256", Conv(3, 32, IMG, IMG, 3, 2, 1, act=1), NCAM)
    _stem_pair(m)
    m.add(
        "avgpool 2x2 s2 -> 64x64 [E: maxpool2d_tm cost as proxy]",
        "maxpool2d_tm",
        NCAM,
        pool_cycles(64, 128, 128),
        0,
        " [E]",
    )
    h, cin = 64, 64
    for i in range(3):
        h = _bottleneck(m, f"l1.{i}", cin, 64, (h, 1, i == 0))
        cin = 256
    for i in range(4):
        h = _bottleneck(m, f"l2.{i}", cin, 128, (h, 2 if i == 0 else 1, i == 0))
        cin = 512
    assert h == 32


def _context(m: Model) -> None:
    m.at(FPN)
    m.conv("FPN lateral 1x1 512->120 @32", Conv(512, D, 32, 32, 1, 1, 0), NCAM)
    m.conv("FPN output 3x3 120->120 @32", Conv(D, D, 32, 32), NCAM)
    m.add(f"FPS {NCAM * 1024}->{NCTX} points: HOST (ISA-blocked)", "HOST", 1, 0, 0)
    m.add(
        f"gather {NCTX} feature rows by host-known FPS indices",
        "gather_rows",
        1,
        gather_rows_cycles(NCTX, D),
    )
    m.gemm("feature + pos-MLP 3->120 (xyz embedding)", (NCTX, 8, D), has_bias=True)
    m.at(CTX)
    for name in ("k K^T", "v V^T"):
        m.gemm(
            f"scene {name} over {NCTX} tok (x{NSC} layers)",
            (NCTX, D, D),
            NSC,
            has_bias=True,
            cm_out=True,
        )
    m.add(
        f"rope K over {NCTX} tok x{NSC} layers (3D rotary, tables host)",
        "rope_tm",
        NSC,
        rope_cycles(NCTX, 128),
    )
    m.gemm(
        f"lang k/v over {NLANG} tok (x{NLG} layers x2)",
        (NLANG, D, D),
        2 * NLG,
        has_bias=True,
        cm_out=True,
    )


def _denoiser(m: Model) -> None:
    m.at(DENOISER)
    n = STEPS
    m.gemm(
        "timestep emb MLP 120->120->120 (host sinusoid)", (1, D, D), 2 * n, has_bias=True, act_out=3
    )
    m.gemm("noisy pose embed + gripper-history embed (4 tok)", (NQ, 16, D), n, has_bias=True)
    m.add("rope q (host sin/cos tables, 4 tok)", "rope_tm", (NSC + NSE) * n, rope_cycles(NQ, 128))
    for i in range(NSC + NLG + NSE):
        kind = "scene" if i < NSC else "lang" if i < NSC + NLG else "self"
        lk = NCTX if kind == "scene" else NLANG if kind == "lang" else NQ
        m.ln(f"LN x2 ({kind} {i})", n * 2, NQ, D)
        m.gemm(f"{kind} {i} q", (NQ, D, D), n, has_bias=True)
        if kind == "self":
            m.gemm(f"self {i} k K^T", (NQ, D, D), n, has_bias=True, cm_out=True)
            m.gemm(f"self {i} v V^T", (NQ, D, D), n, has_bias=True, cm_out=True)
        m.attn(f"{kind} {i}: {NH}x{HDP} (hd 15 padded) {NQ}x{lk}", Att(NH, HDP, NQ, lk), n)
        m.gemm(f"{kind} {i} out_proj +res", (NQ, D, D), n, has_bias=True, has_residual=True)
        m.gemm(f"{kind} {i} FFN fc1 gelu", (NQ, D, FFH), n, has_bias=True, act_out=4)
        m.gemm(f"{kind} {i} FFN fc2 +res", (NQ, FFH, D), n, has_bias=True, has_residual=True)
    m.gemm("heads MLP 120->120 (pos 3, rot 6, gripper 1)", (NQ, D, D), n, has_bias=True, act_out=3)
    m.gemm("heads 120->10", (NQ, D, 10), n, has_bias=True)
    cyc = gated_residual_cycles(1, 128)
    m.add("DDPM update + renormalise quat [E]", "scale + gated_residual_rows", n, cyc, 0, " [E]")


def build() -> Model:
    m = Model(TITLE)
    _trunk(m)
    _context(m)
    _denoiser(m)
    return m
