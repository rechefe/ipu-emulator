"""SAM 2 (Hiera-T, video tracking), 1024x1024, 7 memory frames, FP32, 1 GHz. [M].

Recalled from the sam2 configs: Hiera embed 96, stages (1, 2, 7, 2) (-S: 1, 2, 11, 2),
heads 1 / 2 / 4 / 8 (head dim 96), window spec (8, 4, 14, 7), global blocks (5, 7, 9)
(-S: 7, 10, 13), q-pool 2x2 at the stage transitions, MLP x4, FPN neck d 256; memory
attention 4 layers (d 256, one head of 256, RoPE self-attention over 64x64 tokens,
cross-attention kv_dim 64 over 7 x 4096 + 64 memory tokens, FFN 2048); memory encoder
(mask downsampler 1->4->16->64->256, 2 ConvNeXt blocks); mask decoder (two-way
transformer depth 2, d 256, 8 heads, internal 128; ConvT 256->64, 64->32).

Route: windows up to 128 keys on attn_scores_win / attn_v_win (pooled-query blocks
with q_stride 2), key-chunked attention with attn_merge_tm, the memory cross-attention
V folded into out_proj ((W_o W_v) (P m) + W_o b_v + b_o: P.V at head dim 64 on the
memory bank's channel-major copy, which the memory encoder writes once a frame).
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    Win,
    cdiv,
    cycles_of,
    gated_residual_cycles,
    gather_rows_cycles,
    maxpool_ct_cycles,
    resize_cycles,
    rope_cycles,
)

ID = "sam2"
TITLE = "SAM 2 Hiera-T video tracking (1024^2, 7 memory frames)"
DOCS_M = 2951
PORTED_M = 2959
DOCS_NOTE = "docs counted the stage-2 and stage-4 windowed-attention saving for 2 blocks each, the model has 1 plain block each next to the pooled b1 / b10 (+9.3 M); +0.53 M for the channel-major V^T copy the memory encoder writes; -1.05 M for the mask downsampler's 4->16 and 16->64 convs on the cm route"
VARIANTS = {"hiera_s": "Hiera-S", "mem3": "3 memory frames", "mem1": "1 memory frame"}

HIERA, MEMATT, DECODER, MEMENC = (
    "Hiera image encoder + FPN neck",
    "Memory attention x4",
    "Mask decoder + skip convs",
    "Memory encoder + postproc",
)
DIMS, WINDOW_SPEC = (96, 192, 384, 768), (8, 4, 14, 7)
D, T_TOK = 256, 4096


def _blocks(stages: tuple, glob: tuple, grid: int) -> list[dict]:
    """Per Hiera block: dims, input resolution, pooling, window size (0 = global)."""
    blocks, idx, res = [], 0, grid
    for s, nb in enumerate(stages):
        for b in range(nb):
            pool = b == 0 and s > 0
            ws = 0 if idx in glob else (WINDOW_SPEC[s - 1] if pool else WINDOW_SPEC[s])
            din = DIMS[s - 1] if pool else DIMS[s]
            blocks.append(dict(i=idx, din=din, dout=DIMS[s], res=res, pool=pool, ws=ws))
            if pool:
                res //= 2
            idx += 1
    return blocks


def _hiera_block(m: Model, bl: dict) -> None:
    din, dout, r, ws, pool = (bl[k] for k in ("din", "dout", "res", "ws", "pool"))
    ro, nh = (r // 2 if pool else r), dout // 96
    tag = f"b{bl['i']} {din}->{dout} @{r}" + (" g" if ws == 0 else f" w{ws}")
    if ws:
        nw = (cdiv(r, ws) * ws // ws) ** 2
        tw, tfull = ws * ws, nw * ws * ws
    else:
        nw, tw, tfull = 1, r * r, r * r
    lq = (tw // 4) if pool else tw
    m.ln(f"{tag} LN1", 1, r * r, din)
    if ws:
        m.add(
            f"{tag} window partition (gather_rows)",
            "gather_rows",
            1,
            gather_rows_cycles(tfull, din),
        )
    if pool:
        m.gemm(f"{tag} shortcut proj {din}->{dout}", (r * r, din, dout), has_bias=True)
        m.add(f"{tag} shortcut maxpool 2x2", "maxpool2d_tm_ct", 1, maxpool_ct_cycles(dout, ro, ro))
    m.gemm(f"{tag} q", (tfull, din, dout), has_bias=True)
    if pool:
        m.add(f"{tag} q maxpool 2x2", "maxpool2d_tm_ct", 1, maxpool_ct_cycles(dout, ro, ro))
    if ws and tw <= 128:
        m.attn_win(f"{tag} {nh}x96", Win(nh, 96, tw, nw, 2 if pool else 1, din))
    else:
        for nm in ("k K^T", "v V^T"):
            m.gemm(f"{tag} {nm} per window", (tw, din, dout), nw, has_bias=True, cm_out=True)
        m.attn(f"{tag} {nh}x96 {lq}x{tw}", Att(nh, 96, lq, tw), nw)
    if ws:
        m.add(
            f"{tag} window unpartition (gather_rows)",
            "gather_rows",
            1,
            gather_rows_cycles(ro * ro, dout),
        )
    m.gemm(f"{tag} out_proj +res", (ro * ro, dout, dout), has_bias=True, has_residual=True)
    m.ln(f"{tag} LN2", 1, ro * ro, dout)
    m.gemm(f"{tag} fc1 gelu", (ro * ro, dout, 4 * dout), has_bias=True, act_out=4)
    m.gemm(f"{tag} fc2 +res", (ro * ro, 4 * dout, dout), has_bias=True, has_residual=True)


def _hiera(m: Model, stages: tuple, glob: tuple, img: int) -> None:
    g0 = img // 4
    m.at(HIERA)
    m.conv(f"patch embed 7x7 s4 3->96 @{img}", Conv(3, 96, img, img, 7, 4, 3))
    m.gated_residual("+ abs pos embed", 1, g0 * g0, 96)
    for bl in _blocks(stages, glob, g0):
        _hiera_block(m, bl)
    for d, rr in ((96, 256), (192, 128), (384, 64), (768, 32)):
        m.gemm(f"FPN lateral 1x1 {d}->256 @{rr}", (rr * rr, d, 256), has_bias=True)
    cyc = gated_residual_cycles(4096, 256) + 4096 * 2
    m.add("FPN top-down nearest x2 + add (s32->s16) [E]", "gated_residual_rows", 1, cyc, 0, " [E]")


def _cross_attention(m: Model, layer: str, nmt: int) -> None:
    """Cross-attention with the V fold: P.V at head dim 64, out_proj 64 -> 256."""
    m.gemm(f"{layer} cross q", (T_TOK, D, D), has_bias=True)
    m.gemm(
        f"{layer} cross k K^T (64->256 over {nmt} mem tok)",
        (nmt, 64, D),
        has_bias=True,
        cm_out=True,
    )
    m.add(f"{layer} cross RoPE q,k", "rope_tm", 1, rope_cycles(T_TOK, D) + rope_cycles(nmt, D))
    m.attn(f"{layer} cross 1x256 {T_TOK}x{nmt} (V fold, P.V at 64)", Att(1, 256, T_TOK, nmt, dv=64))
    m.gemm(
        f"{layer} cross out +res (W_o W_v, 64->256)",
        (T_TOK, 64, D),
        has_bias=True,
        has_residual=True,
    )


def _memory_attention(m: Model, nmem: int) -> None:
    nmt = nmem * T_TOK + 64
    m.at(MEMATT)
    for i in range(4):
        t = f"L{i}"
        m.ln(f"{t} LN x3", 3, T_TOK, D)
        m.gemm(f"{t} self q", (T_TOK, D, D), has_bias=True)
        for nm in ("k K^T", "v V^T"):
            m.gemm(f"{t} self {nm}", (T_TOK, D, D), has_bias=True, cm_out=True)
        m.add(f"{t} self RoPE q,k", "rope_tm", 2, rope_cycles(T_TOK, D))
        m.attn(f"{t} self 1x256 {T_TOK}x{T_TOK}", Att(1, 256, T_TOK, T_TOK))
        m.gemm(f"{t} self out +res", (T_TOK, D, D), has_bias=True, has_residual=True)
        _cross_attention(m, t, nmt)
        m.gemm(f"{t} FFN fc1 relu", (T_TOK, D, 2048), has_bias=True, act_out=1)
        m.gemm(f"{t} FFN fc2 +res", (T_TOK, 2048, D), has_bias=True, has_residual=True)
    m.ln("final LN", 1, T_TOK, D)


def _two_way_layer(m: Model, i: int) -> None:
    t, tok, inner = f"L{i}", 8, 128
    m.ln(f"{t} LN x4 (8 tok)", 2, tok, D)
    m.ln(f"{t} LN img", 2, T_TOK, D)
    m.gemm(f"{t} tok self-attn proj", (tok, D, D), 4, has_bias=True)
    m.attn(f"{t} self 8x32 {tok}x{tok}", Att(8, 32, tok, tok))
    m.gemm(f"{t} t->i q 256->128", (tok, D, inner), has_bias=True)
    m.gemm(f"{t} t->i k 256->128 over img", (T_TOK, D, inner), has_bias=True, cm_out=True)
    m.gemm(f"{t} t->i v", (T_TOK, D, inner), has_bias=True, cm_out=True)
    m.attn(f"{t} t->i 8x16 {tok}x{T_TOK}", Att(8, 16, tok, T_TOK))
    m.gemm(f"{t} t->i out 128->256", (tok, inner, D), has_bias=True)
    m.gemm(f"{t} tok MLP 256->2048->256", (tok, D, 2048), has_bias=True, act_out=1)
    m.gemm(f"{t} tok MLP fc2", (tok, 2048, D), has_bias=True)
    m.gemm(f"{t} i->t q 256->128 over img", (T_TOK, D, inner), has_bias=True)
    m.gemm(f"{t} i->t k/v 256->128 (tok)", (tok, D, inner), 2, has_bias=True, cm_out=True)
    m.attn(f"{t} i->t 8x16 {T_TOK}x{tok} (lk 8: 6% lane fill)", Att(8, 16, T_TOK, tok))
    m.gemm(f"{t} i->t out 128->256 over img", (T_TOK, inner, D), has_bias=True)


def _mask_decoder(m: Model) -> None:
    tok, inner = 8, 128
    m.at(DECODER)
    m.gemm("skip conv_s0 1x1 256->32 @256", (256 * 256, D, 32), has_bias=True)
    m.gemm("skip conv_s1 1x1 256->64 @128", (128 * 128, D, 64), has_bias=True)
    for i in range(2):
        _two_way_layer(m, i)
    m.gemm("final t->i attn proj (q,out)", (tok, D, inner), 2, has_bias=True)
    m.gemm("final t->i k/v over img", (T_TOK, D, inner), 2, has_bias=True, cm_out=True)
    m.attn(f"final t->i 8x16 {tok}x{T_TOK}", Att(8, 16, tok, T_TOK))
    m.gemm("ConvT 2x2 256->64 @64 -> 128 (gemm 256->256)", (T_TOK, D, 256), has_bias=True)
    ln = cycles_of("normalize", "layernorm_rows")(128 * 128, 64)
    cyc = 128 * 128 + ln + gated_residual_cycles(128 * 128, 64)
    m.add(
        "ConvT pixel shuffle + LN2d(64)+GELU + add s1 [E regroup]",
        "layernorm_rows + [E]",
        1,
        cyc,
        0,
        " [E]",
    )
    m.gemm("ConvT 2x2 64->32 @128 -> 256 (gemm 64->128)", (128 * 128, 64, 128), has_bias=True)
    cyc = 256 * 256 + gated_residual_cycles(256 * 256, 32)
    m.add("pixel shuffle + GELU + add s0 [E]", "[E] + gated_residual_rows", 1, cyc, 0, " [E]")
    m.gemm(
        "hypernet MLPs 4 x (256->256->256->32) + iou + obj ptr MLP",
        (1, D, D),
        14,
        has_bias=True,
        act_out=1,
    )
    m.gemm("mask = hyper(4x32) . up(32 ch @256^2)", (256 * 256, 32, 4))


def _memory_encoder(m: Model) -> None:
    ln = cycles_of("normalize", "layernorm_rows")
    dw = cycles_of("convolutions", "dwconv2d_tm")
    m.at(MEMENC)
    m.add(
        "mask 256->1024 bilinear (resize_bilinear_tm)",
        "resize_bilinear_tm",
        1,
        resize_cycles(1, 256, 1024),
    )
    ch, hh = 1, 1024
    for co in (4, 16, 64, 256):
        ho = hh // 2
        m.conv(f"mask down conv3x3 s2 {ch}->{co} @{hh}", Conv(ch, co, hh, hh, 3, 2, 1))
        cyc = sum(ln(min(4096, ho * ho - j), co) for j in range(0, ho * ho, 4096))
        m.add(f"  LN2d({co}) + GELU @{ho}", "layernorm_rows act4", 1, cyc)
        ch, hh = co, ho
    m.gemm("mask down 1x1 256->256 @64", (T_TOK, D, D), has_bias=True)
    m.gated_residual("pix_feat + mask_feat", 1, T_TOK, D)
    geo = dict(channels=256, h_in=64, w_in=64, kh=7, kw=7, sh=1, sw=1, ph=3, pw=3, act=0)
    for b in range(2):
        m.add(f"CX{b} dwconv 7x7 256ch @64", "dwconv2d_tm", 1, dw(geo), 256 * 49 * T_TOK)
        m.ln(f"CX{b} LN", 1, T_TOK, D)
        m.gemm(f"CX{b} pw1 256->1024 gelu", (T_TOK, D, 1024), has_bias=True, act_out=4)
        m.gemm(f"CX{b} pw2 1024->256 +res", (T_TOK, 1024, D), has_bias=True, has_residual=True)
    m.gemm("out proj 256->64", (T_TOK, D, 64), has_bias=True)
    m.gemm(
        "memory V^T channel-major copy 256->64 (V fold)", (T_TOK, D, 64), has_bias=True, cm_out=True
    )


def build(
    stages: tuple = (1, 2, 7, 2), glob: tuple = (5, 7, 9), nmem: int = 7, img: int = 1024
) -> Model:
    m = Model(TITLE)
    _hiera(m, stages, glob, img)
    _memory_attention(m, nmem)
    _mask_decoder(m)
    _memory_encoder(m)
    return m


def hiera_s() -> Model:
    return build(stages=(1, 2, 11, 2), glob=(7, 10, 13))


def mem3() -> Model:
    return build(nmem=3)


def mem1() -> Model:
    return build(nmem=1)
