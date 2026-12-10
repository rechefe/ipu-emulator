"""PerAct (Perceiver-Actor), one keyframe inference, FP32, 1 GHz.

Verified (``peract/conf/method/PERACT_BC.yaml``): voxel grid 100, patch 5 (20^3 = 8000 tokens),
2048 latents x 512, depth 6, cross-attention 1 head x 64, latent 8 heads x 64, language fusion ``seq``
(77 CLIP tokens: 8077 context tokens), final_dim 64. [M]: 10 voxel features (rgb, xyz, occupancy,
index) -> 1x1x1 conv to 64, patchify conv 5^3 s5, GEGLU FF x4 (plus a cross FF), the decoder (8000
voxel queries over the 2048 latents, ConvTranspose 5^3, skip concat, final 3x3x3 conv 128 -> 64,
translation 3x3x3 conv 64 -> 1) and the dense rotation / gripper / collision heads.

Route: a 3-D conv as one 2-D call per output slice and depth tap (the residual chains the
accumulation), the cheaper of ``conv2d_tm`` and ``conv2d_tm_c64``; GEMMs over more than 4096 tokens in
4096-token chunks; attention on the ``_hd`` pair with lq split in blocks (the 8000-query decoder in
four blocks of 2000). The 100^3 x 64 volumes need depth-slab streaming: d0 is recomputed per slab
(the ``d0 recompute`` row). Relu stands in for leaky relu. This is the run before
``conv2d_cm_smallcout`` took the 64 -> 1 translation conv (about 3.4 G with it [E], not priced here).
"""

from __future__ import annotations

from pai_mapping.core import Model, cdiv, cycles_of, kernel_test

ID = "peract"
TITLE = "PerAct keyframe inference (100^3 voxels)"
DOCS_M = 4551
PORTED_M = 4551
DOCS_NOTE = ""

VOX, PATCH, NLAT, D, DEPTH = 100, 5, 2048, 512, 6
G = VOX // PATCH
NV = G**3
NLANG, LH, CHD = 77, 8, 64
NKEY = NV + NLANG
IMC, FIN, CIN0, FF = 64, 64, 10, 4


def _chunks(n: int, size: int = 4096) -> list[int]:
    return [size] * (n // size) + ([n % size] if n % size else [])


def _gem(m: Model, name: str, shape: tuple[int, int, int], calls: int = 1, **kw) -> None:
    """gemm_tm over any token count (4096-token chunks; a chunked cm_out writes one cache)."""
    tokens, i, o = shape
    gemm = kernel_test("linear", "gemm_tm")
    cyc, off = 0, 0
    for t in _chunks(tokens):
        k = dict(kw)
        if kw.get("cm_out") and tokens > 4096:
            k |= dict(cache_write=True, key_offset=off, cache_keys=tokens)
        cyc += gemm.expected_cycles(gemm._params(tokens=t, in_features=i, out_features=o, **k))
        off += t
    kind = (
        "gemm_tm" + (" cm_out" if kw.get("cm_out") else "") + (" gated" if kw.get("gated") else "")
    )
    m.add(name, kind, calls, cyc, tokens * i * o)


def _attn(
    m: Model, tag: str, shape: tuple[int, int, int], lq_chunk: int = 2048, calls: int = 1
) -> None:
    """attn_scores_hd -> attn_softmax_tm -> attn_v_hd at head dim 64; shape = (lq, lk, heads)."""
    lq, lk, heads = shape
    sc, sm, pv = (
        cycles_of("attention", k) for k in ("attn_scores_hd", "attn_softmax_tm", "attn_v_hd")
    )
    scores = soft = v = 0
    for q in _chunks(lq, lq_chunk):
        scores += sc(heads, heads, 64, q, lk, False)
        soft += sm(heads, q, lk)
        v += pv(heads, heads, 64, q, lk)
    macs = heads * lq * lk * 64
    m.add(f"scores QK^T {tag}", "attn_scores_hd", calls, scores, macs)
    m.add(f"softmax {tag}", "attn_softmax_tm", calls, soft)
    m.add(f"P V {tag}", "attn_v_hd", calls, v, macs)


def _taps1(n: int, k: int, p: int) -> list[int]:
    return [sum(1 for t in range(k) if 0 <= z - p + t < n) for z in range(n)]


def _conv3d(m: Model, name: str, cin: int, cout: int, geo: tuple[int, int]) -> None:
    """A kd^3 conv on an n^3 volume: per output slice, one 2-D call per clipped depth tap."""
    n, kd = geo
    p = kd // 2
    tp = _taps1(n, kd, p)
    base = dict(h_in=n, w_in=n, kh=kd, kw=kd, sh=1, sw=1, ph=p, pw=p, act=0)
    opts = {}
    if cin <= 128 or cin % 128 == 0:
        c2 = cycles_of("convolutions", "conv2d_tm")
        q = dict(base, cin=cin, cout=cout, residual=False)
        opts["conv2d_tm"] = sum(
            c2(q) if i == 0 else c2(dict(q, residual=True)) for z in tp for i in range(z)
        )
    if cout <= 128:
        c64 = cycles_of("convolutions", "conv2d_tm_c64")
        groups = cdiv(cin, 64)
        q = dict(base, cin=min(cin, 64), cout=cout, residual=False)
        opts["conv2d_tm_c64"] = sum(
            c64(q) if (i == 0 and g == 0) else c64(dict(q, residual=True))
            for z in tp
            for i in range(z)
            for g in range(groups)
        )
    kernel = min(opts, key=opts.get)
    m.add(name, kernel, 1, opts[kernel], cin * cout * sum(tp) ** 3)


def _conv1x1_slices(m: Model, name: str, cin: int, cout: int, n: int) -> None:
    """A 1x1x1 conv at n^3: per slice conv2d_tm_c64 / conv2d_tm / gemm_tm over n*n pixels, cheapest."""
    q = dict(
        cin=cin,
        cout=cout,
        h_in=n,
        w_in=n,
        kh=1,
        kw=1,
        sh=1,
        sw=1,
        ph=0,
        pw=0,
        act=1,
        residual=False,
    )
    gemm = kernel_test("linear", "gemm_tm")
    opts = {
        "conv2d_tm_c64": n * cycles_of("convolutions", "conv2d_tm_c64")(q),
        "conv2d_tm": n * cycles_of("convolutions", "conv2d_tm")(q),
        "gemm_tm": n
        * sum(
            gemm.expected_cycles(
                gemm._params(tokens=t, in_features=cin, out_features=cout, has_bias=True, act_out=3)
            )
            for t in _chunks(n * n)
        ),
    }
    kernel = min(opts, key=opts.get)
    m.add(name, kernel, 1, opts[kernel], cin * cout * n**3)


def build() -> Model:
    m = Model(TITLE)
    m.at("1 voxel patchify + language")
    _conv1x1_slices(m, f"input_preprocess 1x1x1 {CIN0}->{IMC} +relu @100^3", CIN0, IMC, VOX)
    _gem(
        m,
        "patchify 5^3 s5 = gemm 64*125->512 +b (proprio folded into the bias row)",
        (NV, IMC * PATCH**3, D),
        has_bias=True,
    )
    _gem(
        m,
        "lang_preprocess 512->512 +b (77 tokens) + pos-enc seed",
        (NLANG, 512, D),
        has_bias=True,
        has_residual=True,
    )

    m.at("2 input cross-attention (latents <- voxels+lang)")
    m.ln("LN context 8077 tokens", 1, NKEY, D)
    m.ln("LN latents", 1, NLAT, D)
    _gem(m, "q_proj 512->64", (NLAT, D, CHD))
    _gem(m, "k_proj 512->64 (K^T)", (NKEY, D, CHD), cm_out=True)
    _gem(m, "v_proj 512->64 (V^T)", (NKEY, D, CHD), cm_out=True)
    _attn(m, "1x64 2048x8077", (NLAT, NKEY, 1))
    _gem(m, "out_proj 64->512 +res", (NLAT, CHD, D), has_residual=True)
    m.ln("LN cross FF", 1, NLAT, D)
    _gem(m, "FF gate|up 512->4096 (GEGLU)", (NLAT, D, 2 * FF * D))
    _gem(
        m,
        "FF down 2048->512 gated +res",
        (NLAT, FF * D, D),
        has_residual=True,
        gated=True,
        gate_act=2,
    )

    m.at("3 latent self-attention x6")
    m.ln("LN 1 (x6)", DEPTH, NLAT, D)
    _gem(m, "q_proj 512->512 (x6)", (NLAT, D, D), DEPTH)
    _gem(m, "k_proj K^T (x6)", (NLAT, D, D), DEPTH, cm_out=True)
    _gem(m, "v_proj V^T (x6)", (NLAT, D, D), DEPTH, cm_out=True)
    _attn(m, "8x64 2048x2048 (x6)", (NLAT, NLAT, LH), calls=DEPTH)
    _gem(m, "out_proj +res (x6)", (NLAT, D, D), DEPTH, has_residual=True)
    m.ln("LN 2 (x6)", DEPTH, NLAT, D)
    _gem(m, "FF gate|up 512->4096 (GEGLU) (x6)", (NLAT, D, 2 * FF * D), DEPTH)
    _gem(
        m,
        "FF down 2048->512 gated +res (x6)",
        (NLAT, FF * D, D),
        DEPTH,
        has_residual=True,
        gated=True,
        gate_act=2,
    )

    m.at("4 decoder cross-attention (voxel queries <- latents)")
    m.ln("LN queries 8000", 1, NV, D)
    m.ln("LN latents", 1, NLAT, D)
    _gem(m, "q_proj 512->64", (NV, D, CHD))
    _gem(m, "k_proj latents (K^T)", (NLAT, D, CHD), cm_out=True)
    _gem(m, "v_proj latents (V^T)", (NLAT, D, CHD), cm_out=True)
    _attn(m, "1x64 8000x2048 (4 q-chunks of 2000)", (NV, NLAT, 1), lq_chunk=2000)
    _gem(m, "out_proj 64->512 +res", (NV, CHD, D), has_residual=True)

    m.at("5 voxel decoder + heads")
    _conv3d(m, "up0 conv3x3x3 512->64 @20^3 +relu", D, IMC, (G, 3))
    _gem(
        m,
        "up0 ConvTranspose 5^3 s5 64->64 = gemm 64->8000 a token (+ re-layout)",
        (NV, IMC, IMC * PATCH**3),
        has_bias=True,
    )
    _conv3d(m, "final conv3x3x3 128->64 @100^3 (cat[u0, d0]) +relu", 2 * IMC, FIN, (VOX, 3))
    _conv3d(m, "trans_decoder conv3x3x3 64->1 @100^3 (translation heatmap)", FIN, 1, (VOX, 3))
    _conv1x1_slices(m, f"d0 recompute (slab streaming) 1x1x1 {CIN0}->{IMC}", CIN0, IMC, VOX)
    _gem(m, "rot/grip/collision dense 64->256", (1, FIN, 256), has_bias=True, act_out=3)
    _gem(m, "dense 256->256", (1, 256, 256), has_bias=True, act_out=3)
    _gem(m, "out 256->220 (3x72 rot bins + grip 2 + coll 2)", (1, 256, 220), has_bias=True)
    return m
