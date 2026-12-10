"""NoMaD (Sridhar et al. 2023, visualnav-transformer ``nomad.yaml``), deploy step, FP32, 1 GHz.

Config [M] (yaml fetched): image 96 x 96, context 3 (4 observation frames), encoding 256,
EfficientNet-B0 observation encoder (3 ch) and goal encoder (6 ch = last observation + goal),
BatchNorm -> GroupNorm(C // 16) [M], tokens 4 observations + 1 goal = 5, transformer 4 layers x 4 heads,
FF x4 GELU, pre-LN, goal mask as key padding; ConditionalUnet1D down dims [64, 128, 256], kernel 5,
GroupNorm 8, FiLM bias only, step embedding 256; DDPM 10 steps, epsilon prediction, clip, horizon 8 x 2;
deploy = 8 samples, 1 goal, 4 observation frames encoded a step.

Route: the 16 MBConv blocks of each encoder go through the layout search of ``mbconv`` (token-major
``conv2d_tm`` / ``dwconv2d_tm`` / pool + FCs, or ``pwconv2d_cm`` / ``dwconv2d_cm`` / ``se_cm`` /
``groupnorm_cm`` with every conversion charged, stride 2 by ``cm_decimate`` or a strided convert); the
stem, head, transformer and distance head on ``gemm_tm`` and the ``_hd`` pair; the UNet on
``conv1d_tm`` or ``conv1d_tm_c64`` (cheaper where cout <= 64), ``conv_transpose1d_tm``,
``groupnorm_mish_tm`` (with FiLM) and ``gemv_act``; the step cond MLPs once a step, the UNet 8 samples
x 10 steps = 80 times. ``groupnorm_mish_tm`` is the emulator run at T = 4 (``GN_T4``) plus the pinned
slope of 4 (6 with FiLM) words a row a tile; groups above 64 (C = 1152 / 1280) are costed at 64 [E].
[E] token mean with the goal-mask weights (an equal-weight pool), DDPM clip as three passes.
"""

from __future__ import annotations

from pai_mapping import mbconv as mb
from pai_mapping.core import Att, Model, cdiv, cycles_of, gated_residual_cycles

ID = "nomad"
TITLE = "NoMaD deploy (8 samples, 1 goal)"
DOCS_M = 8.62
PORTED_M = 8.62
DOCS_NOTE = ""

# groupnorm_mish_tm at T = 4, emulator runs: (channels, groups, film) -> cycles
GN_T4 = {
    (16, 1, 0): 71, (24, 1, 0): 71, (32, 2, 0): 78, (40, 2, 0): 78, (64, 8, 0): 120,
    (64, 8, 1): 132, (80, 5, 0): 99, (96, 6, 0): 106, (112, 7, 0): 113, (128, 8, 0): 120,
    (128, 8, 1): 132, (144, 9, 0): 150, (192, 12, 0): 171, (240, 15, 0): 192, (256, 8, 0): 143,
    (256, 8, 1): 164, (320, 20, 0): 248, (480, 30, 0): 339, (672, 42, 0): 465,
    (1152, 64, 0): 714, (1280, 64, 0): 735,
}  # fmt: skip
B0 = [
    (3, 1, 32, 16, 1, 1),
    (3, 2, 16, 24, 6, 2),
    (5, 2, 24, 40, 6, 2),
    (3, 2, 40, 80, 6, 3),
    (5, 1, 80, 112, 6, 3),
    (5, 2, 112, 192, 6, 4),
    (3, 1, 192, 320, 6, 1),
]
OBS, GOAL, TRANS, DIST = "obs enc (1 frame) x4", "goal enc x1", "Transformer (5 tok)", "heads"
COND, UNET = "step cond x10", "UNet + sched, 8 samples x 10 steps"
SAMPLES, STEPS, NOBS = 8, 10, 4
_MACS: dict[tuple[str, str], int] = {}
_STRIDE: dict[str, int] = {}


def gn_tm(c: int, rows: int, groups: int | None = None, film: bool = False) -> int:
    """groupnorm_mish_tm: T = 4 emulator run + 4 (6 with FiLM) words a row a tile."""
    g = min(64, c // 16) if groups is None else groups
    return GN_T4[c, g, int(film)] + (6 if film else 4) * cdiv(c, 128) * (rows - 4)


def _gn_row(m: Model, name: str, c: int, rows: int, calls: int = 1) -> None:
    g = c // 16
    cyc = gn_tm(c, rows)
    if g > 64:
        m.add(
            f"{name} (G={g} > 64: costed at G=64) [E]", "groupnorm_mish_tm", calls, cyc, 0, " [E]"
        )
    else:
        m.add(name, "groupnorm_mish_tm", calls, cyc)


def _gn_ops(c: int, hw: int, act: int):  # noqa: ANN202
    def f(layout: str) -> list:
        if layout == "tm":
            return [("tm", gn_tm(c, hw * hw), 0)]
        return [("cm", mb.cm_groupnorm(c, hw, act), 0)]

    return f


def _blocks() -> list:
    out, w = [], 48
    for si, (k, s, cin0, cout, e, rep) in enumerate(B0, start=1):
        for r in range(rep):
            cin = cin0 if r == 0 else cout
            stride = s if r == 0 else 1
            cexp = cin * e
            wo = (w + 2 * (k // 2) - k) // stride + 1
            skip = stride == 1 and cin == cout
            red = max(1, int(cin * 0.25))
            tag = f"s{si}b{r + 1}"
            _STRIDE[tag] = stride
            _MACS[tag, "expand"] = cin * cexp * w * w
            _MACS[tag, "dw"] = cexp * k * k * wo * wo
            _MACS[tag, "SE+project"] = cexp * cout * wo * wo + 2 * cexp * red
            dims, chans, flags = (w, wo, k), (cin, cexp, cout, red), (e, stride, skip)
            out.append((tag, cout, wo, _ops(dims, chans, flags)))
            w = wo
    return out


def _ops(dims: tuple, chans: tuple, flags: tuple):  # noqa: ANN202, C901
    w, wo, k = dims
    cin, cexp, cout, red = chans
    e, stride, skip = flags

    def make(lin0: str) -> list[mb.Op]:  # noqa: C901
        ops = []
        if e != 1:

            def fexp(layout: str) -> list:
                if layout == "tm":
                    return [("tm", mb.tm_pointwise(cin, cexp, w), 0)]
                return [("cm", mb.cm_pointwise(cin, cexp, w, 0), 0)]

            ops.append(mb.Op("expand", cin, w, fexp))
            ops.append(mb.Op("GN1", cexp, w, _gn_ops(cexp, w, 3)))

        def fdw(layout: str) -> list:
            if layout == "tm":
                return [("tm", mb.tm_depthwise(cexp, w, k, stride, 0), 0)]
            d = mb.cm_depthwise(cexp, w, k, 0)
            if d is None:
                return []
            if stride == 1:
                return [("cm", d, 0)]
            cv = mb.convert(cexp, w, "cm", "tm", 2)
            res = [("tm", d + cv, cv)] if cv else []
            dec = mb.decimate(cexp, w)
            return res + ([("cm", d + dec, 0)] if dec else [])

        ops.append(mb.Op("dw", cexp, w, fdw))
        ops.append(mb.Op("GN2", cexp, wo, _gn_ops(cexp, wo, 3)))

        def fsp(layout: str) -> list:
            if layout == "tm":
                cyc = mb.tm_se(cexp, red, wo * wo) + mb.tm_pointwise(cexp, cout, wo)
                return [("tm", cyc, 0)]
            p = mb.cm_pointwise(cexp, cout, wo, 0)
            if p is None or mb.cm_se(cexp, wo) is None:
                return []
            fc = mb.gemm_cycles(1, cexp, red, has_bias=True, act_out=1) + mb.gemm_cycles(
                1, red, cexp, has_bias=True
            )
            return [("cm", mb.cm_se(cexp, wo) + fc + mb.cm_se(cexp, wo, True, cout) + p, 0)]

        ops.append(mb.Op("SE+project", cexp, wo, fsp))
        ops.append(mb.Op("GN3", cout, wo, _gn_ops(cout, wo, 0)))
        if skip:

            def fadd(layout: str) -> list:
                rc = 0 if lin0 == layout else mb.convert(cout, wo, lin0, layout)
                if rc is None:
                    return []
                if layout == "tm":
                    return [("tm", gated_residual_cycles(wo * wo, cout) + rc, rc)]
                rows = cout * mb.cm_plane_blocks(wo)
                return [(layout, gated_residual_cycles(rows, 128) + rc, rc)]

            ops.append(mb.Op("skip add", cout, wo, fadd))
        return ops

    return make


def _encoder_fixed(m: Model, in_ch: int) -> None:
    """Stem, head, pool (token-major, unchanged by the layout search)."""
    h = 48
    m.gemm(f"stem 3x3 s2 {in_ch}->32 (host im2col, tm)", (h * h, 9 * in_ch, 32), has_bias=True)
    _gn_row(m, "stem GN(2)+silu", 32, h * h)
    m.add("head 1x1 320->1280 @3", "conv2d_tm", 1, mb.tm_pointwise(320, 1280, 3), 320 * 1280 * 9)
    _gn_row(m, "head GN(80)+silu", 1280, 9)
    pool = cycles_of("pooling", "global_avgpool_tm")(9, 1280)
    m.add("avg pool 3x3 map", "global_avgpool_tm", 1, pool, 9 * 1280)


def _kernel(name: str, step: mb.Step, stride: int) -> str:
    cm = step.used == "cm"
    table = {
        "expand": ("pwconv2d_cm", "conv2d_tm"),
        "dw": ("dwconv2d_cm", "dwconv2d_tm"),
        "SE+project": ("se_cm + pwconv2d_cm", "se tm + conv2d_tm"),
    }
    if name.startswith("GN"):
        return "groupnorm_cm" if cm else "groupnorm_mish_tm"
    if name == "skip add":
        return "gated_residual_rows"
    label = table[name][0 if cm else 1]
    if name == "dw" and cm and stride == 2:
        label += " + cm_decimate" if step.out == "cm" else " + strided convert"
    return label


def _blocks_rows(m: Model, stage: str, calls: int, plan: mb.Plan) -> None:
    m.at(stage)
    for tag, steps in plan.blocks:
        for st in steps:
            if st.name == "out convert":
                m.add(f"{tag} out convert", "cm_tm_convert", calls, st.cycles)
            else:
                kernel = _kernel(st.name, st, _STRIDE[tag])
                m.add(
                    f"{tag} {st.name} [{st.used}]",
                    kernel,
                    calls,
                    st.cycles,
                    _MACS.get((tag, st.name), 0),
                )


def _conv1d(m: Model, name: str, ci: int, co: int, geo: tuple[int, int, int, int]) -> None:
    t, k, s, p = geo
    plain = cycles_of("convolutions", "conv1d_tm")(ci, co, t, k, s, p)
    best, kernel = plain, "conv1d_tm"
    if co <= 64:
        try:
            c64 = cycles_of("convolutions", "conv1d_tm_c64")(ci, co, t, k, s, p)
        except Exception:  # noqa: BLE001 -- the kernel refusing a shape is not a candidate
            c64 = None
        if c64 is not None and c64 < best:
            best, kernel = c64, "conv1d_tm_c64"
    n = (t + 2 * p - k) // s + 1
    taps = sum(min(k, t - (i * s - p)) - max(0, -(i * s - p)) for i in range(n))
    m.add(name, kernel, SAMPLES * STEPS, best, ci * co * taps)


def _unet(m: Model) -> None:
    m.at(UNET)
    calls = SAMPLES * STEPS
    blocks = [
        ("down0", 2, 64, 8), ("down0", 64, 64, 8), ("down1", 64, 128, 4), ("down1", 128, 128, 4),
        ("down2", 128, 256, 2), ("down2", 256, 256, 2), ("mid", 256, 256, 2), ("mid", 256, 256, 2),
        ("up0", 512, 128, 2), ("up0", 128, 128, 2), ("up1", 256, 64, 4), ("up1", 64, 64, 4),
    ]  # fmt: skip
    for lvl, ci, co, t in blocks:
        _conv1d(m, f"{lvl} Res {ci}->{co} conv k5 (b0)", ci, co, (t, 5, 1, 2))
        m.add(
            f"{lvl} Res {co} GN(8)+Mish+FiLM-bias @T{t}",
            "groupnorm_mish_tm film",
            calls,
            gn_tm(co, t, 8, True),
        )
        _conv1d(m, f"{lvl} Res {co}->{co} conv k5 (b1)", co, co, (t, 5, 1, 2))
        m.add(f"{lvl} Res {co} GN(8)+Mish @T{t}", "groupnorm_mish_tm", calls, gn_tm(co, t, 8))
        if ci != co:
            _conv1d(m, f"{lvl} Res {ci}->{co} residual 1x1", ci, co, (t, 1, 1, 0))
        m.add(
            f"{lvl} Res {co} out = b1 + residual",
            "gated_residual_rows",
            calls,
            gated_residual_cycles(t, co),
        )
    convt = cycles_of("convolutions", "conv_transpose1d_tm")
    for c, t in [(64, 8), (128, 4)]:
        _conv1d(m, f"down Conv1d k3 s2 {c} @{t}", c, c, (t, 3, 2, 1))
    for c, t in [(128, 2), (64, 4)]:
        m.add(
            f"up ConvTranspose1d k4 s2 {c} @{t}",
            "conv_transpose1d_tm",
            calls,
            convt(c, c, t),
            c * c * 2 * (2 * t - 1),
        )
    _conv1d(m, "final Conv1dBlock 64 k5", 64, 64, (8, 5, 1, 2))
    m.add("final GN(8)+Mish", "groupnorm_mish_tm", calls, gn_tm(64, 8, 8))
    _conv1d(m, "final Conv1d 1x1 64->2", 64, 2, (8, 1, 1, 0))
    sched = 5 * 8 + 2 + 2 * gated_residual_cycles(8, 2)
    m.add("DDPM step: x0, mean, + sigma*z", "scale + gated_residual_rows", calls, sched)
    clip = 3 * gated_residual_cycles(8, 2)
    m.add("clip_sample to [-1,1] (3 passes) [E]", "[E] no clamp kernel", calls, clip, 0, " [E]")


def _cond(m: Model) -> None:
    m.at(COND)
    gv = cycles_of("linear", "gemv_act")
    m.add("step embed MLP 256->1024 (Mish)", "gemv_act", STEPS, gv(1, 256, 1024, 0, 2), 256 * 1024)
    m.add("step embed MLP 1024->256", "gemv_act", STEPS, gv(1, 1024, 256, 0, 0), 1024 * 256)
    for co in (64, 64, 128, 128, 256, 256, 256, 256, 128, 128, 64, 64):
        m.add(
            f"cond Mish+Linear 512->{co} (FiLM bias)",
            "gemv_act",
            STEPS,
            gv(1, 512, co, 2, 0),
            512 * co,
        )


def _transformer(m: Model) -> None:
    tokens, d, layers = 5, 256, 4
    m.at(TRANS)
    m.gemm(
        "compress obs 1280->256 +b +PE seed (4 frames)",
        (4, 1280, 256),
        has_bias=True,
        has_residual=True,
    )
    m.gemm("compress goal 1280->256 +b +PE seed", (1, 1280, 256), has_bias=True, has_residual=True)
    m.ln("layer x4: LayerNorm 1", layers, tokens, d)
    m.gemm("layer x4: q proj +b", (tokens, d, d), layers, has_bias=True)
    m.gemm(
        "layer x4: k proj (cm_out)",
        (tokens, d, d),
        layers,
        has_bias=True,
        cm_out=True,
        cache_keys=tokens,
    )
    m.gemm(
        "layer x4: v proj (cm_out)",
        (tokens, d, d),
        layers,
        has_bias=True,
        cm_out=True,
        cache_keys=tokens,
    )
    m.attn("layer x4: 4x64 5x5 goal key mask", Att(4, 64, tokens, tokens, masked=True), layers)
    m.gemm("layer x4: out proj +b +res", (tokens, d, d), layers, has_bias=True, has_residual=True)
    m.ln("layer x4: LayerNorm 2", layers, tokens, d)
    m.gemm("layer x4: ff 256->1024 +b gelu", (tokens, d, 1024), layers, has_bias=True, act_out=4)
    m.gemm(
        "layer x4: ff 1024->256 +b +res",
        (tokens, 1024, d),
        layers,
        has_bias=True,
        has_residual=True,
    )
    pool = cycles_of("pooling", "global_avgpool_tm")(tokens, d)
    m.add(
        "token mean (goal-mask weights as an equal-weight pool) [E]",
        "global_avgpool_tm",
        1,
        pool,
        0,
        " [E]",
    )
    m.at(DIST)
    for i, o in [(256, 256), (256, 64), (64, 16), (16, 1)]:
        m.gemm(f"dist head {i}->{o} +b", (1, i, o), has_bias=True, act_out=3 if o > 1 else 0)


def build() -> Model:
    m = Model(TITLE)
    plan = mb.network(_blocks())
    for stage, in_ch, calls in ((OBS, 3, NOBS), (GOAL, 6, 1)):
        enc = Model().at(stage)
        _encoder_fixed(enc, in_ch)
        for row in enc.rows:
            row.calls *= calls
        m.extend(enc)
        _blocks_rows(m, stage, calls, plan)
    _transformer(m)
    _cond(m)
    _unet(m)
    return m
