"""3D Diffuser Actor, 4 cameras 256x256 RGB-D, 100 DDPM steps, FP32, 1 GHz. [M].

Verified against the official training scripts (nickgkan/3d_diffuser_actor, ``train_trajectory_peract.sh``,
``_gnfactor.sh`` and ``_calvin.sh``): embedding C = 192 (the class default of 60 is never used),
8 heads (head dim 24), FFN 4 x C = 768, 100 diffusion timesteps for PerAct / GNFactor (CALVIN
uses 25 steps), 4 self-attention and 2 + 2 cross-attention layers per the code, 4 PerAct cameras.
Only the outline of the rest is verified (README: CLIP text instructions on the host, a 3D scene
from depth, 3D relative attention with rotary positions, diffusion of the end-effector translation
and rotation with an optional gripper history). Recalled [M]: CLIP RN50 trunk to res3 (stride 8,
32x32x512 a camera; the bottleneck stride sits in the 3x3 conv), FPN lateral 1x1 512 -> 192 +
3x3 192 -> 192, farthest-point subsampling (host) to 820 context tokens, denoiser with 4 query
tokens (1 noisy keypose + 3 gripper-history), 6 relative cross-attention layers to the scene,
2 to language (16 CLIP tokens); the rotary tables are host-computed.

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
    embedding_cycles,
    gated_residual_cycles,
    kernel_test,
    pool_cycles,
    rope_tm_cycles,
)

ID = "diffuser_actor_3d"
TITLE = "3D Diffuser Actor (4 cameras, 100 DDPM steps)"

D, NH, HDP, NQ, STEPS = 192, 8, 24, 4, 100
NCAM, IMG, NCTX, NLANG = 4, 256, 820, 16
NSC, NLG, NSE, FFH = 6, 2, 4, 768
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
    m.conv(f"FPN lateral 1x1 512->{D} @32", Conv(512, D, 32, 32, 1, 1, 0), NCAM)
    m.conv(f"FPN output 3x3 {D}->{D} @32", Conv(D, D, 32, 32), NCAM)
    m.add(f"FPS {NCAM * 1024}->{NCTX} points: HOST (ISA-blocked)", "HOST", 1, 0, 0)
    m.add(
        f"gather {NCTX} feature rows by host-known FPS indices",
        "gather_rows",
        1,
        embedding_cycles(NCTX, D),
    )
    m.gemm(f"feature + pos-MLP 3->{D} (xyz embedding)", (NCTX, 8, D), has_bias=True)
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
        rope_tm_cycles(NCTX, D, HDP),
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
        f"timestep emb MLP {D}->{D}->{D} (host sinusoid)",
        (1, D, D),
        2 * n,
        has_bias=True,
        act_out=3,
    )
    m.gemm("noisy pose embed + gripper-history embed (4 tok)", (NQ, 16, D), n, has_bias=True)
    m.add(
        "rope q (host sin/cos tables, 4 tok)",
        "rope_tm",
        (NSC + NSE) * n,
        rope_tm_cycles(NQ, D, HDP),
    )
    for i in range(NSC + NLG + NSE):
        kind = "scene" if i < NSC else "lang" if i < NSC + NLG else "self"
        lk = NCTX if kind == "scene" else NLANG if kind == "lang" else NQ
        m.ln(f"LN x2 ({kind} {i})", n * 2, NQ, D)
        m.gemm(f"{kind} {i} q", (NQ, D, D), n, has_bias=True)
        if kind == "self":
            m.gemm(f"self {i} k K^T", (NQ, D, D), n, has_bias=True, cm_out=True)
            m.gemm(f"self {i} v V^T", (NQ, D, D), n, has_bias=True, cm_out=True)
        m.attn(f"{kind} {i}: {NH}x{HDP} {NQ}x{lk}", Att(NH, HDP, NQ, lk), n)
        m.gemm(f"{kind} {i} out_proj +res", (NQ, D, D), n, has_bias=True, has_residual=True)
        m.gemm(f"{kind} {i} FFN fc1 gelu", (NQ, D, FFH), n, has_bias=True, act_out=4)
        m.gemm(f"{kind} {i} FFN fc2 +res", (NQ, FFH, D), n, has_bias=True, has_residual=True)
    m.gemm(f"heads MLP {D}->{D} (pos 3, rot 6, gripper 1)", (NQ, D, D), n, has_bias=True, act_out=3)
    m.gemm(f"heads {D}->10", (NQ, D, 10), n, has_bias=True)
    cyc = gated_residual_cycles(1, D)
    m.add("DDPM update + renormalise quat [E]", "scale + gated_residual_rows", n, cyc, 0, " [E]")


def build() -> Model:
    m = Model(TITLE)
    _trunk(m)
    _context(m)
    _denoiser(m)
    return m
