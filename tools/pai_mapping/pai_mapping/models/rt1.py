"""RT-1 (35M, google-research/robotics_transformer), 6 images a step, FP32, 1 GHz.

EfficientNet-B3 at 300 x 300 (width 1.2, depth 1.4; FiLM from the USE embedding is host, once per
instruction), TokenLearner(8), 6 frames, an 8-layer causal decoder over 48 tokens (512 wide, 8 heads x
128, FF 512; the head size 128 is inferred from the paper's 19 M transformer parameters), 11 x 256-bin action head. ``cached`` re-encodes one new image a step (the other five
come from the token cache).

Route: the 26 MBConv blocks go through the layout search of ``mbconv``: expand / depthwise /
squeeze-excite + project on the token-major kernels (``conv2d_tm`` with cin split in main + remainder
tensors, ``dwconv2d_tm``, pool + FCs + ``channel_scale_rows``) or on the pixels-in-lanes kernels
(``pwconv2d_cm``, ``dwconv2d_cm``, ``se_cm``), every conversion charged (``cm_tm_convert``,
``cm_tm_convert_bf``), a stride-2 depthwise as ``dwconv2d_cm`` + ``cm_decimate`` or a strided convert.
cm stops where the expanded channels pass 255 (the ``pwconv2d_cm`` / ``se_cm`` limit). The stem (host
im2col, ``gemm_tm``), head, token projection, TokenLearner and the transformer are on ``gemm_tm`` and
the ``_hd`` attention pair. The step total is a formula sum, not an emulator run.
"""

from __future__ import annotations

from pai_mapping import mbconv as mb
from pai_mapping.core import Att, Model, cycles_of

ID = "rt1"
TITLE = "RT-1 (6 images a step, EfficientNet-B3 on cm + tm kernels)"
VARIANTS = {"cached": "one new image a step (token cache)"}

# (k, stride, cin, cout, expand, repeats)
STAGES = [
    (3, 1, 40, 24, 1, 2),
    (3, 2, 24, 32, 6, 3),
    (5, 2, 32, 48, 6, 3),
    (3, 2, 48, 96, 6, 5),
    (5, 1, 96, 136, 6, 5),
    (5, 2, 136, 232, 6, 6),
    (3, 1, 232, 384, 6, 2),
]
ENC, TL, TR = "EffNet-B3 stem / head", "TokenLearner (1 image)", "Transformer (8 layers)"
BLOCKS = "EffNet-B3 MBConv blocks (layout search)"
D, NH, HD, FF, NL, NLAYERS, LOGITS = 512, 8, 128, 512, 48, 8, 256
_MACS: dict[tuple[str, str], int] = {}
_STRIDE: dict[str, int] = {}


def _blocks() -> list:
    out, w = [], 150
    for si, (k, s, cin0, cout, e, rep) in enumerate(STAGES, start=1):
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
            out.append(
                (tag, cout, wo, _ops(tag, (w, wo, k), (cin, cexp, cout, red), (e, stride, skip)))
            )
            w = wo
    return out


def _ops(tag: str, dims: tuple, chans: tuple, flags: tuple):  # noqa: ANN202, C901
    del tag
    w, wo, k = dims
    cin, cexp, cout, red = chans
    e, stride, skip = flags

    def make(lin0: str) -> list[mb.Op]:  # noqa: C901
        ops = []
        if e != 1:

            def fexp(layout: str) -> list:
                if layout == "tm":
                    return [("tm", mb.tm_pointwise(cin, cexp, w, act=2), 0)]
                return [("cm", mb.cm_pointwise(cin, cexp, w, 1), 0)]

            ops.append(mb.Op("expand", cin, w, fexp))

        def fdw(layout: str) -> list:
            if layout == "tm":
                return [("tm", mb.tm_depthwise(cexp, w, k, stride, 2), 0)]
            d = mb.cm_depthwise(cexp, w, k, 1)
            if d is None:
                return []
            if stride == 1:
                return [("cm", d, 0)]
            cv = mb.convert(cexp, w, "cm", "tm", 2)
            res = [("tm", d + cv, cv)] if cv else []
            dec = mb.decimate(cexp, w)
            return res + ([("cm", d + dec, 0)] if dec else [])

        ops.append(mb.Op("dw", cexp, w, fdw))

        def fsp(layout: str) -> list:
            rc = 0 if lin0 == layout else mb.convert(cin, w, lin0, layout)
            if skip and rc is None:
                return []
            rc = rc if skip else 0
            if layout == "tm":
                cyc = mb.tm_se(cexp, red, wo * wo) + mb.tm_pointwise(cexp, cout, wo, resid=skip)
                return [("tm", cyc + rc, rc)]
            p = mb.cm_pointwise(cexp, cout, wo, 0, skip)
            if p is None or mb.cm_se(cexp, wo) is None:
                return []
            fc = mb.gemm_cycles(1, cexp, red, has_bias=True, act_out=1) + mb.gemm_cycles(
                1, red, cexp, has_bias=True
            )
            cyc = mb.cm_se(cexp, wo) + fc + mb.cm_se(cexp, wo, True, cout) + p
            return [("cm", cyc + rc, rc)]

        ops.append(mb.Op("SE+project", cexp, wo, fsp))
        return ops

    return make


def _kernel(name: str, step: mb.Step, stride: int) -> str:
    cm = step.used == "cm"
    base = {"expand": ("pwconv2d_cm", "conv2d_tm"), "dw": ("dwconv2d_cm", "dwconv2d_tm")}
    base["SE+project"] = ("se_cm + pwconv2d_cm", "se tm + conv2d_tm")
    label = base[name][0 if cm else 1] if name in base else "cm_tm_convert"
    if name == "dw" and cm and stride == 2:
        label += " + cm_decimate" if step.out == "cm" else " + strided convert"
    return label + (" + convert" if step.conv and name in base else "")


def _fixed(m: Model) -> None:
    """Stem, head, token projection, TokenLearner (token-major, unchanged by the layout search)."""
    gemm = mb.gemm_cycles
    m.at(ENC)
    px = 150 * 150
    full, rem = divmod(px, 4096)
    m.add(
        "stem 3x3 s2 3->40 +swish (host im2col, out tm)",
        "gemm_tm",
        full,
        gemm(4096, 27, 40, has_bias=True, act_out=1),
        4096 * 27 * 40,
    )
    m.add(
        "stem tail call", "gemm_tm", 1, gemm(rem, 27, 40, has_bias=True, act_out=1), rem * 27 * 40
    )
    m.add(
        "head 1x1 384->1536 +swish @10",
        "conv2d_tm",
        1,
        mb.tm_pointwise(384, 1536, 10, act=2),
        384 * 1536 * 100,
    )
    m.add(
        "token proj 1x1 1536->512 (tm)",
        "conv2d_tm",
        1,
        mb.tm_pointwise(1536, 512, 10),
        1536 * 512 * 100,
    )
    cyc = gemm(100, 1536, 512, cm_out=True, cache_keys=100, has_bias=True)
    m.add(
        "token proj 1536->512 (cm_out, V^T for TokenLearner)",
        "gemm_tm cm_out",
        1,
        cyc,
        100 * 1536 * 512,
    )
    m.at(TL)
    m.ln("LayerNorm 100 x 512", 1, 100, 512)
    m.gemm("MLP 512->64 +b gelu", (100, 512, 64), has_bias=True, act_out=4)
    m.gemm("MLP 64->8 x2 heads (cm_out)", (100, 64, 16), has_bias=True, cm_out=True, cache_keys=100)
    m.add(
        "softmax over 100 pixels (2 x 8 rows)",
        "attn_softmax_tm",
        1,
        cycles_of("attention", "attn_softmax_tm")(2, 8, 100),
    )
    pv = cycles_of("attention", "attn_v_hd")(2, 2, 256, 8, 100)
    m.add("8 tokens = softmax . pixels (2 virtual heads of 256)", "attn_v_hd", 1, pv, 8 * 100 * 512)


def _transformer(m: Model) -> None:
    m.at(TR)
    m.gemm(
        "token embedding 512->512 +b (pos emb as residual seed)",
        (NL, D, D),
        has_bias=True,
        has_residual=True,
    )
    n = NLAYERS
    m.ln("layer x8: LayerNorm 1", n, NL, D)
    m.gemm("layer x8: q proj 512->1024 +b", (NL, D, NH * HD), n, has_bias=True)
    m.gemm(
        "layer x8: k proj (K^T cm_out)",
        (NL, D, NH * HD),
        n,
        has_bias=True,
        cm_out=True,
        cache_keys=NL,
    )
    m.gemm(
        "layer x8: v proj (V^T cm_out)",
        (NL, D, NH * HD),
        n,
        has_bias=True,
        cm_out=True,
        cache_keys=NL,
    )
    m.attn("layer x8: 8x128 48x48 causal", Att(NH, HD, NL, NL, masked=True), n)
    m.gemm(
        "layer x8: out proj 1024->512 +b +res",
        (NL, NH * HD, D),
        n,
        has_bias=True,
        has_residual=True,
    )
    m.ln("layer x8: LayerNorm 2", n, NL, D)
    m.gemm("layer x8: ff Dense 512->512 +b +res", (NL, D, FF), n, has_bias=True, has_residual=True)
    m.gemm("action head 512->256 (11 dims) +b", (11, D, LOGITS), has_bias=True)


def _build(images: int) -> Model:
    m = Model(f"{TITLE}, {images} image(s)")
    enc = Model()
    _fixed(enc)
    plan = mb.network(_blocks())
    enc.at(BLOCKS)
    for tag, steps in plan.blocks:
        for st in steps:
            if st.name == "out convert":
                kernel, macs = "cm_tm_convert", 0
            else:
                kernel, macs = _kernel(st.name, st, _STRIDE[tag]), _MACS[tag, st.name]
            enc.add(f"{tag} {st.name} [{st.used}]", kernel, 1, st.cycles, macs)
    for row in enc.rows:
        row.calls *= images
    m.extend(enc)
    _transformer(m)
    return m


def build() -> Model:
    return _build(6)


def cached() -> Model:
    return _build(1)
