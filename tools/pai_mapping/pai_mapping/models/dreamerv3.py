"""DreamerV3 size100m ("L", about 100M) on the IPU kernels, FP32, 1 GHz.

Config = danijar/dreamerv3 main (configs.yaml, rssm.py): RSSM deter 6144, hidden 768, 32 x 48
categoricals, 8 blocks, enc / dec depth 48, mults [2, 3, 4, 4] (96, 144, 192, 192), kernel 5,
strided False (stride-1 conv + 2x2 max-pool), units 768, RMS norm, SiLU, 255 symexp-twohot
bins, imagination 15 steps from 16 x 64 starts, 64x64 DMC images, action dim 6, proprio 24 (assumed).

Variants: ``build()`` acting per env step (repo default), ``acting_strided`` (k5 s2 convs),
``acting_2023`` (the paper's Table 3 100M size on the 2023 code: k4 s2 "same"-padded CNN
64 -> 32 -> 16 -> 8 -> 4, embedding 4 x 4 x 384 = 6144, dense GRU + LayerNorm, deter 6144, units 768,
CNN base 48, 32 x 48 latents), ``imagination`` (train-time
forward only, 128-token chunks: the largest that fits 512 MiB beside 371 MiB of weights),
``decoder`` (per image), ``decoder_convt`` (strided ConvT, estimated).

Route: conv2d_tm with cin 144 / 192 split in two calls (the second chained as the residual),
cout tails (16 / 64) on conv2d_tm_agg; 2x2 pools on maxpool2d_tm_ct. [E] SiLU after the norm
(3 cycles a row), the norm over a split tensor, ConvT as a sub-pixel conv, nearest upsample
(host / DMA, uncosted), categorical sampling (host).
"""

from __future__ import annotations

from pai_mapping.core import (
    Model,
    cdiv,
    cycles_of,
    kernel_test,
    taps,
)

ID = "dreamerv3"
TITLE = "DreamerV3-L acting (one env step)"
VARIANTS = {
    "acting_strided": "acting, strided=True",
    "acting_2023": "acting, 2023 variant",
    "imagination": "train-time imagination (one batch)",
    "decoder": "decoder per image",
    "decoder_convt": "decoder per image, ConvT estimate",
}

D, HID, CLS, STO, BLK, UN = 6144, 768, 48, 32, 8, 768
DB = D // BLK
S_REAL, S_PAD = STO * CLS, STO * 64
DEPTH, K = 48, 5
CH = [DEPTH * mult for mult in (2, 3, 4, 4)]
ACT, PROP, BINS, H_IMG, IMAG_B, CHUNK = 6, 24, 255, 15, 16 * 64, 128
SILU_CPR = 3  # [E] cycles a 128-lane row for a standalone SiLU (gemm_tm's gated pre-pass rate)
DETER = [(DB, DB)] * BLK
STOCH = [(S_PAD, S_REAL)]
FEAT = DETER + STOCH


def tiles(n: int) -> int:
    return cdiv(n, 128)


def _gemm_cycles(tokens: int, i: int, o: int, bias: bool, res: bool) -> int:
    gemm = kernel_test("linear", "gemm_tm")
    return gemm.expected_cycles(
        gemm._params(tokens=tokens, in_features=i, out_features=o, has_bias=bias, has_residual=res)
    )


def _chain(m: Model, name: str, shape: tuple[int, int, int], parts: list, **opts) -> None:
    """One Linear over the concatenation of ``parts`` [(i_pad, i_real)].

    shape = (calls, tokens, out); opts: bias, o_real. One gemm_tm at one token (the parts are
    adjacent in XMEM), else a K-split chain with each call seeding the next as the residual.
    """
    calls, tokens, out = shape
    bias, o_real = opts.get("bias", False), opts.get("o_real", out)
    if tokens == 1:
        parts = [(sum(a for a, _ in parts), sum(b for _, b in parts))]
    for k, (ip, ir) in enumerate(parts):
        label = f"{name} [{ip}->{out}]" + (f" part{k}" if len(parts) > 1 else "")
        cyc = _gemm_cycles(tokens, max(ip, 2), out, bias and k == 0, k > 0)
        m.add(label, "gemm_tm", calls, cyc, tokens * ir * o_real)


def _norm_silu(m: Model, name: str, calls: int, tokens: int, f: int) -> None:
    m.rms(f"{name} rmsnorm {f}", calls, tokens, f)
    m.add(
        f"{name} silu {f} [E {SILU_CPR}/row]",
        "[E] silu",
        calls,
        tokens * tiles(f) * SILU_CPR,
        0,
        " [E]",
    )


def _lin_norm_silu(m: Model, name: str, shape: tuple[int, int, int], parts: list) -> None:
    _chain(m, name, shape, parts)
    _norm_silu(m, name, shape[0], shape[1], shape[2])


def _mlp_head(m: Model, name: str, calls: int, tokens: int, spec: tuple[int, int]) -> None:
    """``layers`` x [Linear -> Norm -> SiLU 768] then Linear 768 -> out (+bias)."""
    layers, out = spec
    for i in range(layers):
        parts = FEAT if i == 0 else [(UN, UN)]
        _lin_norm_silu(m, f"{name} l{i}", (calls, tokens, UN), parts)
    _chain(m, f"{name} out", (calls, tokens, out), [(UN, UN)], bias=True)


def _core(m: Model, name: str, calls: int, tokens: int) -> None:
    """RSSM core: dynin0/1/2, BlockLinear dynhid + norm, dyngru, GRU cell."""
    t = tokens
    _lin_norm_silu(m, f"{name} dynin0 deter", (calls, t, UN), DETER)
    _lin_norm_silu(m, f"{name} dynin1 stoch", (calls, t, UN), STOCH)
    _lin_norm_silu(m, f"{name} dynin2 action", (calls, t, UN), [(128, ACT)])
    _chain(m, f"{name} dynhid x-part blk", (calls * BLK, t, DB), [(UN, UN)] * 3)
    m.add(
        f"{name} dynhid h-part blk [768->768 +res]",
        "gemm_tm",
        calls * BLK,
        _gemm_cycles(t, DB, DB, False, True),
        t * DB * DB,
    )
    nb, f = (1, D) if t == 1 else (BLK, DB)
    m.rms(f"{name} dynhid rmsnorm {f} x{nb}", calls * nb, t, f)
    m.add(f"{name} dynhid silu {D} [E]", "[E] silu", calls, t * tiles(D) * SILU_CPR, 0, " [E]")
    m.add(
        f"{name} dyngru blk [768->2304]",
        "gemm_tm",
        calls * BLK,
        _gemm_cycles(t, DB, 3 * DB, False, False),
        t * DB * 3 * DB,
    )
    rnn = cycles_of("elementwise", "rnn_cell_tm")
    if t == 1:
        m.add(f"{name} GRU cell hidden {D}", "rnn_cell_tm", calls, rnn(1, D, False, True))
    else:
        m.add(
            f"{name} GRU cell blk hidden {DB} x{BLK}",
            "rnn_cell_tm",
            calls * BLK,
            rnn(t, DB, False, True),
        )


# --- convolutions ---------------------------------------------------------------


def _conv_cycles(cin: int, cout: int, size: tuple[int, int, int, int]) -> tuple[int, str]:
    """(cycles, kernel) of a k x k conv on conv2d_tm (cin split) or with an agg tail."""
    h, k, s, pad = size
    agg = kernel_test("convolutions", "conv2d_tm_agg")
    d = agg.shape(cin, cout, h, h, k=k, sh=s, sw=s, ph=pad, pw=pad, act=0)

    def split_cin(q: dict) -> int:
        if q["cin"] > 128 and q["cin"] % 128:
            return agg.conv2d_tm_cycles(dict(q, cin=128)) + agg.conv2d_tm_cycles(
                dict(q, cin=q["cin"] - 128, residual=True)
            )
        return agg.conv2d_tm_cycles(q)

    options = [(split_cin(d), "conv2d_tm (cin split)" if cin > 128 and cin % 128 else "conv2d_tm")]
    if cout > 128:
        tail = split_cin(dict(d, cout=128)) + agg.expected_cycles(dict(d, cout=cout - 128))
        options.append((tail, "conv2d_tm + conv2d_tm_agg tail"))
    return min(options)


def _conv(m: Model, name: str, cin: int, cout: int, geo: tuple[int, int, int, int, int]) -> int:
    """geo = (calls, h, k, stride, pad); returns the output size."""
    calls, h, k, s, pad = geo
    cyc, kernel = _conv_cycles(cin, cout, (h, k, s, pad))
    ho = (h + 2 * pad - k) // s + 1
    m.add(
        f"{name} conv {cin}->{cout} k{k} s{s} {h}x{h}->{ho}x{ho}",
        kernel,
        calls,
        cyc,
        cout * cin * taps(h, k, s, pad) ** 2,
    )
    return ho


def _pool(m: Model, name: str, calls: int, c: int, h: int) -> int:
    ho = (h - 1) // 2 + 1
    cyc = cycles_of("pooling", "maxpool2d_tm_ct")(dict(channels=c, h_in=h, w_in=h, k=2))
    m.add(f"{name} maxpool 2x2 {c}ch {h}x{h}->{ho}x{ho}", "maxpool2d_tm_ct", calls, cyc)
    return ho


def _encoder(m: Model, mode: str) -> tuple[int, int]:
    """The image encoder; returns (padded, real) embedding length."""
    h, cin = 64, 3
    m.at("enc")
    layers = CH if mode != "2023" else [48, 96, 192, 384]
    for i, c in enumerate(layers):
        if mode == "repo":
            _conv(m, f"enc{i}", cin, c, (1, h, K, 1, 2))
            h = _pool(m, f"enc{i}", 1, c, h)
            _norm_silu(m, f"enc{i}", 1, h * h, c)
        elif mode == "strided":
            h = _conv(m, f"enc{i}", cin, c, (1, h, K, 2, 2))
            _norm_silu(m, f"enc{i}", 1, h * h, c)
        else:
            h = _conv(m, f"enc{i}", cin, c, (1, h, 4, 2, 1))
            m.ln(f"enc{i} layernorm {c}", 1, h * h, c)
            m.add(f"enc{i} silu {c} [E]", "[E] silu", 1, h * h * tiles(c) * SILU_CPR, 0, " [E]")
        cin = c
    emb = h * h * cin
    return (emb if mode == "2023" else h * h * 128 * tiles(cin)), emb


def _enc_vec(m: Model) -> None:
    _lin_norm_silu(m, "encvec l0", (1, 1, UN), [(128, PROP)])
    for i in (1, 2):
        _lin_norm_silu(m, f"encvec l{i}", (1, 1, UN), [(UN, UN)])


def build() -> Model:
    return acting("repo")


def acting(mode: str = "repo") -> Model:
    m = Model(f"{TITLE} ({mode})")
    emb_pad, emb = _encoder(m, mode)
    _enc_vec(m)
    m.at("rssm")
    _core(m, "core", 1, 1)
    _lin_norm_silu(
        m, "obs0 [deter|img emb|vec emb]", (1, 1, UN), [(D, D), (emb_pad, emb), (UN, UN)]
    )
    _chain(
        m,
        f"obslogit [{UN}->{S_PAD} ({S_REAL} real)]",
        (1, 1, S_PAD),
        [(UN, UN)],
        bias=True,
        o_real=S_REAL,
    )
    m.softmax_groups("obs softmax_groups unimix G48", 1, 1, S_REAL, CLS)
    m.at("actor")
    _mlp_head(m, "actor", 1, 1, (3, 2 * ACT))
    return m


def acting_strided() -> Model:
    return acting("strided")


def acting_2023() -> Model:
    m = Model(f"{TITLE} (2023 variant)")
    emb_pad, emb = _encoder(m, "2023")
    _enc_vec(m)
    s23 = S_REAL
    m.at("rssm")
    _chain(m, f"img_in [{s23}+A -> 768]", (1, 1, UN), [(s23 + 128, s23 + ACT)])
    m.ln("img_in layernorm 768", 1, 1, UN)
    m.add("img_in silu [E]", "[E] silu", 1, tiles(UN) * SILU_CPR, 0, " [E]")
    _chain(m, "gru Linear [768|6144 -> 18432]", (1, 1, 3 * D), [(UN, UN), (D, D)])
    m.ln("gru layernorm 18432", 1, 1, 3 * D)
    m.add(
        f"GRU cell hidden {D}",
        "rnn_cell_tm",
        1,
        cycles_of("elementwise", "rnn_cell_tm")(1, D, False, True),
    )
    _lin_norm_silu(m, "obs0 [deter|emb|vec]", (1, 1, UN), [(D, D), (emb_pad, emb), (UN, UN)])
    _chain(m, f"obslogit 768->{s23}", (1, 1, s23), [(UN, UN)], bias=True)
    m.softmax_groups("obs softmax_groups unimix G48", 1, 1, s23, CLS)
    m.at("actor")
    for i in range(3):
        parts = [(D, D), (s23, s23)] if i == 0 else [(UN, UN)]
        _chain(m, f"actor l{i}", (1, 1, UN), parts)
        m.ln(f"actor l{i} layernorm", 1, 1, UN)
        m.add(f"actor l{i} silu [E]", "[E] silu", 1, tiles(UN) * SILU_CPR, 0, " [E]")
    _chain(m, "actor out", (1, 1, 2 * ACT), [(UN, UN)], bias=True)
    return m


def imagination(chunk: int = CHUNK) -> Model:
    """15 steps x (actor + core + prior), heads at 16 states, for 1024 starts in chunks."""
    m = Model("DreamerV3-L imagination, 1024 starts x 15 steps")
    nch, t = IMAG_B // chunk, chunk
    c15, c16 = nch * H_IMG, nch * (H_IMG + 1)
    m.at("actor")
    _mlp_head(m, f"actor(T={t})", c15, t, (3, 2 * ACT))
    m.at("core")
    _core(m, f"core(T={t})", c15, t)
    m.at("prior")
    for i in range(2):
        _lin_norm_silu(m, f"prior l{i}", (c15, t, UN), DETER if i == 0 else [(UN, UN)])
    _chain(m, f"prior logit [{UN}->{S_PAD}]", (c15, t, S_PAD), [(UN, UN)], bias=True, o_real=S_REAL)
    m.softmax_groups("prior softmax_groups unimix G48", c15, t, S_REAL, CLS)
    for stage, name, spec in (
        ("reward", "reward", (1, BINS)),
        ("cont", "cont", (1, 1)),
        ("critic", "value", (3, BINS)),
        ("critic", "slow value [regulariser fwd]", (3, BINS)),
    ):
        m.at(stage)
        _mlp_head(m, f"{name}(T={t})", c16, t, spec)
    m.at("decode")
    for head in ("rw", "va", "sv"):
        m.softmax_groups(f"twohot softmax 255->256 G128 ({head})", c16, t, 256, 128)
        m.add(
            f"twohot bin dot 256->1 ({head})",
            "gemm_tm",
            c16,
            _gemm_cycles(t, 256, 1, False, False),
            t * BINS,
        )
    return m


def decoder(convt: bool = False) -> Model:
    """Per image: latent -> image (training only)."""
    m = Model("DreamerV3-L decoder per image" + (" (ConvT estimate)" if convt else ""))
    m.at("dec")
    _chain(m, "dec sp0 BlockLinear deter 768->384 x8", (BLK, 1, 384), [(DB, DB)])
    _lin_norm_silu(m, "dec sp1 stoch->2048", (1, 1, 2048), STOCH)
    _chain(m, "dec sp2 2048->3072", (1, 1, 3072), [(2048, 2048)])
    _norm_silu(m, "dec sp", 1, 1, 3072)
    h, cin = 4, 192
    for i, c in enumerate([192, 144, 96] + ([3] if convt else [])):
        if convt:
            _convt(m, f"dec{i}", cin, c, h)
            h *= 2
            if c != 3:
                _norm_silu(m, f"dec{i}", 1, h * h, c)
        else:
            h *= 2
            _conv(m, f"dec{i}", cin, c, (1, h, K, 1, 2))
            _norm_silu(m, f"dec{i}", 1, h * h, c)
        cin = c
    if not convt:
        _conv(m, "dec out", cin, 3, (1, h * 2, K, 1, 2))
    return m


def _convt(m: Model, name: str, cin: int, cout: int, h: int) -> None:
    """[E] ConvTranspose k5 s2 as the sub-pixel conv (kernel 3, 4x cout) + pixel shuffle."""
    kk = cdiv(K, 2)
    cyc, kernel = _conv_cycles(cin, 4 * cout, (h, kk, 1, kk - 1))
    macs = cout * cin * K * K * h * h
    m.add(
        f"{name} ConvT k5 s2 {cin}->{cout} {h}x{h} [E: sub-pixel conv]",
        kernel + " [E]",
        1,
        cyc,
        macs,
        " [E]",
    )


def decoder_convt() -> Model:
    return decoder(convt=True)
