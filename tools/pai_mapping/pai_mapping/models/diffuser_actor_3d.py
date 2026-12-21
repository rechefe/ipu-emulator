"""3D Diffuser Actor, one PerAct keyframe: 4 cameras 256x256 RGB-D, 100 DDPM steps, FP32, 1 GHz.

Read from nickgkan/3d_diffuser_actor at 4faf00bd: ``scripts/train_keypose_peract.sh`` and
``online_evaluation_rlbench/eval_peract.sh`` (the released keyframe policy: embedding C = 120,
FPS factor 5, history 3, 100 steps, ``lang_enhanced`` off), ``utils/encoder.py``, ``utils/layers.py``
and ``trajectory_optimization/diffuser_actor.py``. 8 heads of 15; a denoiser FFN is C -> C -> C
with ReLU. (C = 192 belongs to the trajectory scripts, e.g. CALVIN's, which run 25 steps.)

Once an inference: the CLIP RN50 to res5 (every conv at stride 1, a stage's first block
average-pools) and the FPN's top-down path down to res3, 32x32 a camera = 4096 context tokens; two
vision-to-language layers (FFN 4 C) on 53 tokens; three gripper-history layers (3 queries on 4096);
K and V of the 4096 tokens for the denoiser's two cross-attention layers. A step: the one noisy
pose token attends to the language and to the 4096 tokens, then 8 self-attention layers (4 shared,
2 for rotation, 2 for position) run over it and the 819 tokens farthest-point sampling keeps, each
attention and each FFN behind an adaLN of the step. The step changes every token of those 8 layers,
so nothing in them can be cached.

Inferred: one trajectory token (keypose mode predicts one pose; the evaluation loop itself was not
read). On the host: the CLIP text encoder, the depth resize, the rotary tables and the farthest-point
sampling, which reads the 4096 x 120 context features back.

Route: a head of 15 is padded to 16 lanes, so the projections are 120 -> 128 and the MAC counts stay
at 120 and 15. The rotation runs on all 120 channels before they split into heads, so one pair in
eight straddles two heads of 15: two passes, head dim 16 inside a head and 32 across two. adaLN
x (1 + scale) + shift is ``channel_scale_rows``, and the shift goes through the next GEMM's weight
into its bias (a one-token GEMM). [E]: the average pools at ``maxpool2d_tm_ct``'s cost, the FPN's
nearest x2, the DDPM update.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    convert_cycles,
    cycles_of,
    embedding_cycles,
    gated_residual_cycles,
    kernel_test,
    maxpool_ct_cycles,
    rope_cm_cycles,
    rope_tm_cycles,
    tiles_of,
)

ID = "diffuser_actor_3d"
TITLE = "3D Diffuser Actor (PerAct keyframe: 4 cameras, 100 DDPM steps)"

C, NH, HD, STEPS = 120, 8, 15, 100
CPAD, HDP = 128, 16
NCAM, IMG, NLANG, NHIST = 4, 256, 53, 3
NCTX = NCAM * 32 * 32
NFPS = NCTX // 5
NSELF = NFPS + 1
TRUNK, FPN, ONCE, DENOISER = (
    "CLIP RN50 trunk x4 cams",
    "FPN to res3 x4 cams",
    "Language, gripper, K/V (once)",
    "Denoiser x100 steps",
)
BLOCKS = ((64, 3), (128, 4), (256, 6), (512, 3))
RELU, SILU = 3, 1


# --- the image trunk -------------------------------------------------------------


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
        m.add("tm->cm convert 32 ch @128", "cm_tm_convert_bf", NCAM, cv_in)
        for (cin, cout), cyc in zip(((32, 32), (32, 64)), cm, strict=True):
            macs = Conv(cin, cout, 128, 128).macs
            m.add(f"stem conv3x3 {cin}->{cout} @128 (cm)", "conv2d_cm_smallcout", NCAM, cyc, macs)
        m.add("cm->tm convert 64 ch @128", "cm_tm_convert_bf", NCAM, cv_out)
    else:
        m.extend(tm)


def _avgpool(m: Model, name: str, channels: int, h_out: int) -> None:
    """[E] 2x2 stride 2 average pool: the max pool's walk, the 1/4 folded into the next weights."""
    cyc = maxpool_ct_cycles(channels, h_out, h_out)
    m.add(f"{name} avgpool 2x2 -> {h_out}", "maxpool2d_tm_ct", NCAM, cyc, 0, " [E]")


def _bottleneck(m: Model, tag: str, cin: int, w: int, geo: tuple[int, int]) -> None:
    """CLIP's Bottleneck, ``geo`` = (h, h_out): stride 1 convs, the pool between them."""
    h, ho = geo
    m.conv(f"{tag} 1x1 {cin}->{w} @{h}", Conv(cin, w, h, h, 1, act=1), NCAM)
    m.conv(f"{tag} 3x3 {w}->{w} @{h}", Conv(w, w, h, h, act=1), NCAM)
    if ho != h:
        _avgpool(m, f"{tag} {w} ch", w, ho)
        _avgpool(m, f"{tag} shortcut {cin} ch", cin, ho)
    m.conv(f"{tag} 1x1 {w}->{4 * w} @{ho}", Conv(w, 4 * w, ho, ho, 1, res=1), NCAM)
    if cin != 4 * w:
        m.conv(f"{tag} shortcut 1x1 {cin}->{4 * w} @{ho}", Conv(cin, 4 * w, ho, ho, 1), NCAM)


def _trunk(m: Model) -> None:
    m.at(TRUNK)
    m.conv("stem conv3x3 s2 3->32 @256", Conv(3, 32, IMG, IMG, 3, 2, 1, act=1), NCAM)
    _stem_pair(m)
    _avgpool(m, "stem 64 ch", 64, 64)
    h, cin = 64, 64
    for stage, (w, depth) in enumerate(BLOCKS):
        for i in range(depth):
            ho = h // 2 if stage and i == 0 else h
            _bottleneck(m, f"l{stage + 1}.{i}", cin, w, (h, ho))
            h, cin = ho, 4 * w


def _fpn(m: Model) -> None:
    """torchvision's FeaturePyramidNetwork, only the part res3's output reads."""
    m.at(FPN)
    m.conv(f"inner 1x1 2048->{C} @8", Conv(2048, C, 8, 8, 1), NCAM)
    for cin, h in ((1024, 16), (512, 32)):
        row = NCAM * 2 * h * h * tiles_of(C)
        m.add(f"nearest x2 -> {h}", "[E] nearest x2 (row copy)", 1, row, 0, " [E]")
        m.conv(f"inner 1x1 {cin}->{C} @{h} + top-down", Conv(cin, C, h, h, 1, res=1), NCAM)
    m.conv(f"output 3x3 {C}->{C} @32", Conv(C, C, 32, 32), NCAM)


# --- attention layers --------------------------------------------------------------


def _proj(m: Model, name: str, tokens: int, calls: int = 1, **kw) -> None:
    """A C -> C projection into 8 heads padded to 16 lanes."""
    m.gemm(name, (tokens, C, CPAD), calls, macs=tokens * C * C, has_bias=True, **kw)


def _kv(m: Model, name: str, tokens: int, calls: int, rope: bool) -> None:
    """K^T and V^T, keys in the lanes, and K's rotation (one call a head: its own angles)."""
    _proj(m, f"{name} K^T", tokens, calls, cm_out=True)
    _proj(m, f"{name} V^T", tokens, calls, cm_out=True)
    if rope:
        tiles = tiles_of(tokens)
        for heads, hd in ((NH, HDP), (NH // 2, 2 * HDP)):
            cyc = rope_cm_cycles(1, hd, tiles)
            m.add(f"{name} rope K^T, {hd} rows", "rope", heads * calls, cyc)


def _rope_q(m: Model, name: str, tokens: int, calls: int) -> None:
    for hd in (HDP, 2 * HDP):
        cyc = rope_tm_cycles(tokens, CPAD, hd)
        m.add(f"{name} rope q, head dim {hd}", "rope_tm", calls, cyc)


def _out(m: Model, name: str, tokens: int, calls: int) -> None:
    """out_proj from the padded heads, the residual, the post-norm."""
    shape, macs = (tokens, CPAD, C), tokens * C * C
    m.gemm(f"{name} out_proj +res", shape, calls, macs=macs, has_bias=True, has_residual=True)
    m.ln(f"{name} LN", calls, tokens, C)


def _ffn(m: Model, name: str, shape: tuple[int, int], calls: int) -> None:
    """``shape`` = (tokens, hidden): fc1 + ReLU, fc2 + the residual, the post-norm."""
    tokens, hidden = shape
    m.gemm(f"{name} fc1 relu", (tokens, C, hidden), calls, has_bias=True, act_out=RELU)
    m.gemm(f"{name} fc2 +res", (tokens, hidden, C), calls, has_bias=True, has_residual=True)
    m.ln(f"{name} FFN LN", calls, tokens, C)


def _adaln(m: Model, name: str, tokens: int, calls: int, users: int) -> None:
    """x (1 + scale), the shift folded into the bias of the ``users`` GEMMs that read x."""
    m.gemm(f"{name} adaLN", (1, C, 2 * CPAD), calls, macs=2 * C * C, has_bias=True)
    scale = cycles_of("elementwise", "channel_scale_rows")(tokens, C)
    m.add(f"{name} x (1 + scale)", "channel_scale_rows", calls, scale, tokens * C)
    _proj(m, f"{name} shift -> bias", 1, calls * users)


def _att(lq: int, lk: int) -> Att:
    return Att(NH, HDP, lq, lk, d_real=HD)


def _once(m: Model) -> None:
    m.at(ONCE)
    m.gemm(f"instruction 512->{C}", (NLANG, 512, C), has_bias=True)
    name = f"vision->language {NCTX}x{NLANG}"
    _kv(m, name, NLANG, 2, rope=False)
    _proj(m, f"{name} q", NCTX, 2)
    m.attn(name, _att(NCTX, NLANG), 2)
    _out(m, name, NCTX, 2)
    _ffn(m, name, (NCTX, 4 * C), 2)

    name = f"gripper history {NHIST}x{NCTX}"
    _kv(m, name, NCTX, 3, rope=True)
    _proj(m, f"{name} q", NHIST, 3)
    _rope_q(m, name, NHIST, 3)
    m.attn(name, _att(NHIST, NCTX), 3)
    _out(m, name, NHIST, 3)
    _ffn(m, name, (NHIST, C), 3)
    m.gemm(f"gripper embedding {NHIST * C}->{C} relu", (1, NHIST * C, C), has_bias=True,
           act_out=RELU)  # fmt: skip
    m.gemm(f"gripper embedding {C}->{C}", (1, C, C), has_bias=True)

    _kv(m, "denoiser language", NLANG, 1, rope=False)
    _kv(m, "denoiser cross", NCTX, 2, rope=True)
    m.add(f"FPS {NCTX}->{NFPS} (dynamic indices)", "HOST", 1, 0)
    m.add(f"gather {NFPS} context rows", "gather_rows", 1, embedding_cycles(NFPS, C))


def _denoiser(m: Model) -> None:
    m.at(DENOISER)
    n = STEPS
    m.gemm(f"pose token 9->{C}", (1, 9, C), n, has_bias=True)
    m.gemm("step MLP fc1 relu (host sinusoid)", (1, C, C), n, has_bias=True, act_out=RELU)
    m.gemm("step MLP fc2 + gripper, silu", (1, C, C), n, has_bias=True, act_out=SILU)

    name = f"pose->language 1x{NLANG}"
    _proj(m, f"{name} q", 1, n)
    m.attn(name, _att(1, NLANG), n)
    _out(m, name, 1, n)

    for name, tokens, lk, layers in (
        (f"cross 1x{NCTX}", 1, NCTX, 2 * n),
        (f"self {NSELF}x{NSELF}", NSELF, NSELF, 8 * n),
    ):
        own_kv = tokens == lk
        _adaln(m, name, tokens, layers, users=3 if own_kv else 1)
        _proj(m, f"{name} q", tokens, layers)
        _rope_q(m, name, tokens, layers)
        if own_kv:
            _kv(m, name, tokens, layers, rope=True)
        m.attn(name, _att(tokens, lk), layers)
        _out(m, name, tokens, layers)
        _adaln(m, f"{name} FFN", tokens, layers, users=1)
        _ffn(m, name, (tokens, C), layers)

    m.gemm("rotation / position proj", (1, C, C), 2 * n, has_bias=True)
    m.gemm("3 heads fc1 relu", (1, C, C), 3 * n, has_bias=True, act_out=RELU)
    for head, out in (("rotation", 6), ("position", 3), ("openness", 1)):
        m.gemm(f"{head} fc2 {C}->{out}", (1, C, out), n, has_bias=True)
    cyc = gated_residual_cycles(1, 9)
    m.add("DDPM update", "gated_residual_rows", n, cyc, 0, " [E]")


def build() -> Model:
    m = Model(TITLE)
    _trunk(m)
    _fpn(m)
    _once(m)
    _denoiser(m)
    return m
