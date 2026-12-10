"""DINO-WM (gaoyuezhou/dino_wm): DINOv2 encode, ViT predictor rollout, one CEM plan, FP32, 1 GHz.

Verified from the repo: encoder ``dinov2_vits14`` (``x_norm_patchtokens``), 224 px -> 16 x 16 = 256
patches x 384 (257 tokens inside the encoder); predictor ``ViTPredictor`` depth 6, 16 heads x 64
(inner 1024), MLP 2048, pre-LN, erf GELU, q / k / v without bias, final LN, block-causal frame mask;
``num_hist`` 3, ``frameskip`` 5, ``concat_dim`` 1: the 10-wide action and 10-wide proprio embeddings
are tiled onto every patch, so the token dim is 404 = 384 + 10 + 10; CEM: horizon 5, 300 samples,
top 30, 30 optimisation steps. From memory: obs_0 is one frame, so ``rollout`` makes 5 predict calls
over windows of 1, 2, 3, 3, 3 frames; the goal and obs_0 are encoded once (the repo re-encodes obs_0
300 x 30 times: a 9,000-image waste not counted here).

Default ``build()``: one CEM plan with block-causal key-tile skipping (three query-block calls of lq
256 over lk 256 / 512 / 768, no mask) = 30 iterations x 300 samples x 5 calls + 2 encodes. Variants:
``noskip`` (one masked 768 x 768 attention), ``encode`` (one image).

Route: ``gemm_tm`` (K^T, V^T cm_out; samples in groups of 4096 // (window x 256) tokens) and the
cheaper of the ``_hd`` and ``_tm`` attention pairs per call. The objective, top-k, action embedding
and ``replace_actions_from_z`` are host / elementwise and not costed.
"""

from __future__ import annotations

from pai_mapping.core import Att, Model

ID = "dino_wm"
TITLE = "DINO-WM CEM plan (300 samples x 30 iterations, key-tile skipping)"
DOCS_M = 5929700
PORTED_M = 5929678
DOCS_NOTE = "same plan; the docs figure is the 5,929.7 G of the old script, rounded to 0.1 G. The encode (51.15 M against 51.37 M) and the no-skip masked attention (6,527 G against 6,564 G) now take the cheaper attn_*_tm pair"
VARIANTS = {
    "noskip": "CEM plan without key-tile skipping",
    "encode": "one image through the DINOv2 encoder",
}

D, P, H, HD, MLP, DEP, NP = 404, 1024, 16, 64, 2048, 6, 256
WINDOWS = [1, 2, 3, 3, 3]
NS, IT = 300, 30
ENC, PRED = "DINOv2 encode (2 images)", "Predictor rollout"


def _encode(m: Model, calls: int) -> None:
    t, w, h, d, mlp = 257, 384, 6, 64, 1536
    m.gemm(
        "patch embed 588->384 +b +pos(res)",
        (256, 588, 384),
        calls,
        has_bias=True,
        has_residual=True,
    )
    n = 12 * calls
    m.ln("LN1", n, t, w)
    m.gemm("q +b", (t, w, w), n, has_bias=True)
    m.gemm("k +b K^T", (t, w, w), n, has_bias=True, cm_out=True)
    m.gemm("v +b V^T", (t, w, w), n, has_bias=True, cm_out=True)
    m.attn(f"{h}x{d} {t}x{t}", Att(h, d, t, t), n)
    m.gemm("proj +b +res", (t, w, w), n, has_bias=True, has_residual=True)
    m.ln("LN2", n, t, w)
    m.gemm("fc1 +b gelu(erf)", (t, w, mlp), n, has_bias=True, act_out=4)
    m.gemm("fc2 +b +res", (t, mlp, w), n, has_bias=True, has_residual=True)
    m.ln("final LN (x_norm_patchtokens, 257 rows)", calls, t, w)


def _chunks(b: int, bmax: int) -> list[int]:
    return [bmax] * (b // bmax) + ([b % bmax] if b % bmax else [])


def _predict(m: Model, w: int, iters: int, skip: bool) -> None:
    """One predict call over a window of ``w`` frames for the 300 samples, ``iters`` times."""
    for b in sorted(set(_chunks(NS, 4096 // (w * NP)))):
        count = _chunks(NS, 4096 // (w * NP)).count(b) * iters
        tok = b * w * NP
        t = f"w{w} g{b}"
        m.ln(f"{t} LN1", DEP * count, tok, D)
        m.gemm(f"{t} q (no bias)", (tok, D, P), DEP * count)
        m.gemm(f"{t} k K^T", (tok, D, P), DEP * count, cm_out=True)
        m.gemm(f"{t} v V^T", (tok, D, P), DEP * count, cm_out=True)
        m.gemm(f"{t} out +b +res", (tok, P, D), DEP * count, has_bias=True, has_residual=True)
        m.ln(f"{t} LN2", DEP * count, tok, D)
        m.gemm(f"{t} fc1 +b gelu(erf)", (tok, D, MLP), DEP * count, has_bias=True, act_out=4)
        m.gemm(f"{t} fc2 +b +res", (tok, MLP, D), DEP * count, has_bias=True, has_residual=True)
        m.ln(f"{t} final LN", count, tok, D)
    calls = NS * DEP * iters
    if skip:
        for f in range(w):
            m.attn(
                f"w{w} block f{f} {H}x{HD} {NP}x{NP * (f + 1)}", Att(H, HD, NP, NP * (f + 1)), calls
            )
    else:
        m.attn(f"w{w} {H}x{HD} {w * NP}x{w * NP}", Att(H, HD, w * NP, w * NP, masked=w > 1), calls)


def _plan(skip: bool) -> Model:
    m = Model(TITLE if skip else TITLE + " (no skipping)")
    m.at(ENC)
    _encode(m, 2)
    m.at(PRED)
    for w in WINDOWS:
        _predict(m, w, IT, skip)
    return m


def build() -> Model:
    return _plan(True)


def noskip() -> Model:
    return _plan(False)


def encode() -> Model:
    m = Model("DINOv2 ViT-S/14 encode, one image").at(ENC)
    _encode(m, 1)
    return m
