"""Mamba Policy (Cao 2024, dp3_mamba), one inference = point-cloud encoder + 10 DDIM UNet steps, FP32, 1 GHz.

Verified from the repo: horizon 4, 2 observation steps, down dims 128 / 256 / 512, kernel 5,
GroupNorm 8, FiLM, DDIM 10 steps, step embedding 128, action 26, agent position 24 (Adroit).
[M]: 1024 points (the yaml task says 512), encoder output 64 + 64 a frame, Mamba defaults (state 16,
conv 4, expand 2, dt rank ceil(D / 16)). Each UNet ResBlock carries a Mamba block and an attention
block (8 heads, native head dim 16 / 32 / 64).

Route: ``conv1d_tm`` / ``conv_transpose1d_tm`` for the UNet convs, ``groupnorm_mish_tm`` (FiLM runs
are emulator measurements at G = 8, listed in ``GN_FILM``), ``gemv_act`` for the FiLM / step MLPs,
``gemm_tm`` and the ``_hd`` / ``_tm`` attention pair. [E] the selective scan has no kernel in the
mapping's costing: ``scan_cycles`` is the proposed kernel's formula (0.5% of the inference).
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Model,
    cdiv,
    cycles_of,
    gated_residual_cycles,
    gn_cycles,
    kernel_test,
)

ID = "mamba_policy"
TITLE = "Mamba Policy (PointNet encoder + 10 DDIM UNet steps)"
DOCS_M = 5.15
PORTED_M = 5.16
DOCS_NOTE = "same cycles as the docs (5,158,885); the docs figure was truncated, not rounded"

# groupnorm_mish_tm with FiLM, G = 8, emulator measurements: (channels, T) -> cycles
GN_FILM = {(128, 4): 132, (256, 2): 140, (512, 1): 172, (256, 1): 136, (128, 2): 120}
ENC, UNET = "PointNet enc (once)", "UNet step"
ADIM, STEPS = 26, 10
COND = 128 + 2 * 128


def gemv_cycles(i: int, o: int, act_in: int, act_out: int) -> int:
    """gemv_act at one row."""
    return (
        6
        + 2 * (act_in > 0)
        + 2 * cdiv(i, 128)
        + (act_out > 0)
        + (act_out == 2)
        + 2
        + cdiv(o, 128) * (i + cdiv(i, 128) + 1)
    )


def scan_cycles(tokens: int, d_inner: int) -> int:
    """[E] the proposed selective-scan kernel: 6 cycles a tile step, 2 / 4 MULT a state."""
    return cdiv(d_inner, 128) * (16 * 2 + 6 + (tokens - 1) * (16 * 4 + 6)) + 12


def _taps(n: int, k: int, s: int, p: int) -> int:
    out = (n + 2 * p - k) // s + 1
    return sum(min(k, n - (i * s - p)) - max(0, -(i * s - p)) for i in range(out))


def _conv(m: Model, name: str, ci: int, co: int, geo: tuple[int, int, int, int]) -> None:
    t, k, s, p = geo
    cyc = cycles_of("convolutions", "conv1d_tm")(ci, co, t, k, s, p)
    m.add(name, "conv1d_tm", 1, cyc, ci * co * _taps(t, k, s, p))


def _mamba_block(m: Model, tag: str, d: int, t: int) -> None:
    di, rank = 2 * d, cdiv(d, 16)
    m.ln(f"{tag} LN1", 1, t, d)
    m.gemm(f"{tag} in_proj x", (t, d, di))
    m.gemm(f"{tag} in_proj z", (t, d, di))
    dw = cycles_of("convolutions", "dwconv2d_tm")
    geo = dict(channels=di, h_in=1, w_in=t, kh=1, kw=4, sh=1, sw=1, ph=0, pw=3, act=2)
    m.add(f"{tag} dwconv k4 + silu", "dwconv2d_tm", 1, dw(geo), di * 4 * t)
    m.gemm(f"{tag} x_proj {di}->{rank + 32}", (t, di, rank + 32))
    m.gemm(f"{tag} dt_proj {rank}->{di} +b", (t, rank, di), has_bias=True)
    m.add(
        f"{tag} SELECTIVE SCAN (proposed kernel) [E]",
        "[E] selective_scan (proposed)",
        1,
        scan_cycles(t, di),
        di * 16 * (2 + 3 * (t - 1)),
        " [E]",
    )
    m.gemm(
        f"{tag} out_proj gated silu(z)*y +res",
        (t, di, d),
        has_residual=True,
        gated=True,
        gate_act=0,
    )
    m.ln(f"{tag} LN2", 1, t, d)
    m.gemm(f"{tag} mlp fc1 gelu", (t, d, 4 * d), act_out=4)
    m.gemm(f"{tag} mlp fc2 +res", (t, 4 * d, d), has_residual=True)
    m.ln(f"{tag} attn LN1", 1, t, d)
    m.gemm(f"{tag} q", (t, d, d))
    m.gemm(f"{tag} k^T cm_out", (t, d, d), cm_out=True)
    m.gemm(f"{tag} v^T cm_out", (t, d, d), cm_out=True)
    m.attn(f"{tag} attn 8x{d // 8} {t}x{t}", Att(8, d // 8, t, t))
    m.gemm(f"{tag} attn proj +b +res", (t, d, d), has_bias=True, has_residual=True)
    m.ln(f"{tag} attn LN2", 1, t, d)
    m.gemm(f"{tag} mlp2 fc1 gelu", (t, d, 4 * d), act_out=4)
    m.gemm(f"{tag} mlp2 fc2 +res", (t, 4 * d, d), has_residual=True)


def _block(m: Model, tag: str, ci: int, co: int, t: int) -> None:
    _conv(m, f"{tag} conv k5 {ci}->{co}", ci, co, (t, 5, 1, 2))
    m.add(f"{tag} GN+Mish+FiLM", "groupnorm_mish_tm film", 1, GN_FILM[co, t])
    _mamba_block(m, tag, co, t)
    if ci != co:
        _conv(m, f"{tag} residual 1x1", ci, co, (t, 1, 1, 0))
    m.add(f"{tag} residual add", "gated_residual_rows", 1, gated_residual_cycles(t, co))
    m.add(
        f"{tag} FiLM Mish+Linear {COND}->{2 * co}",
        "gemv_act",
        1,
        gemv_cycles(COND, 2 * co, 2, 0),
        COND * 2 * co,
    )


def _encoder(m: Model) -> None:
    pts, frames = 1024, 2
    m.at(ENC)
    m.gemm("pointnet 3->64 (+LN relu)", (pts * frames, 3, 64))
    m.gemm("64->128", (pts * frames, 64, 128))
    m.gemm("128->256", (pts * frames, 128, 256))
    for f in (64, 128, 256):
        m.add(
            f"LN+relu {f}",
            "layernorm_rows act=1",
            1,
            cycles_of("normalize", "layernorm_rows")(pts * frames, f),
        )
    pool = kernel_test("pooling", "maxpool_points").cycle_model(256, frames, pts)
    m.add("max over points", "maxpool_points", 1, pool)
    m.gemm("final 256->64 (+LN)", (frames, 256, 64))
    m.ln("LN 64", 1, frames, 64)
    m.gemm("state mlp 24->64->64", (frames, 24, 64))
    m.gemm("state mlp 64->64", (frames, 64, 64))


def _unet(m: Model) -> None:
    m.at(UNET)
    m.add("timestep MLP 128->512 mish", "gemv_act", 1, gemv_cycles(128, 512, 0, 2), 128 * 512)
    m.add("timestep MLP 512->128", "gemv_act", 1, gemv_cycles(512, 128, 0, 0), 512 * 128)
    plan: list = [
        ("d0a", ADIM, 128, 4),
        ("d0b", 128, 128, 4),
        "dn128",
        ("d1a", 128, 256, 2),
        ("d1b", 256, 256, 2),
        "dn256",
        ("d2a", 256, 512, 1),
        ("d2b", 512, 512, 1),
        ("m0", 512, 512, 1),
        ("m1", 512, 512, 1),
        ("u0a", 1024, 256, 1),
        ("u0b", 256, 256, 1),
        "up256",
        ("u1a", 512, 128, 2),
        ("u1b", 128, 128, 2),
        "up128",
    ]
    convt = cycles_of("convolutions", "conv_transpose1d_tm")
    for b in plan:
        if b == "dn128":
            _conv(m, "downsample conv k3 s2 128", 128, 128, (4, 3, 2, 1))
        elif b == "dn256":
            _conv(m, "downsample conv k3 s2 256", 256, 256, (2, 3, 2, 1))
        elif b == "up256":
            m.add(
                "upsample convT k4 s2 256",
                "conv_transpose1d_tm",
                1,
                convt(256, 256, 1),
                256 * 256 * 2,
            )
        elif b == "up128":
            m.add(
                "upsample convT k4 s2 128",
                "conv_transpose1d_tm",
                1,
                convt(128, 128, 2),
                128 * 128 * 2 * 3,
            )
        else:
            _block(m, *b)
    _conv(m, "final conv k5 128", 128, 128, (4, 5, 1, 2))
    m.add("final GN+Mish", "groupnorm_mish_tm", 1, gn_cycles(128, 4, 8))
    _conv(m, "final 1x1 128->26", 128, ADIM, (4, 1, 1, 0))
    cyc = 5 * 4 * 2 + 2 + gated_residual_cycles(4, ADIM)
    m.add("DDIM update", "scale+gated_residual_rows", 1, cyc)


def build() -> Model:
    m = Model(TITLE)
    _encoder(m)
    _unet(m)
    # the UNet step runs STEPS times
    for row in m.rows:
        if row.stage == UNET:
            row.calls *= STEPS
    return m
