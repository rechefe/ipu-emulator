"""OpenVLA-7B (DINOv2-L + SigLIP so400m vision, Llama-2 7B prefill + 7 decode steps), FP32, 1 GHz. [M].

Config: DINOv2-L/14 (224 px, 256 patches + cls + 4 registers = 261 tokens, 23 of 24 layers
used), SigLIP so400m/14 (256 tokens, 26 of 27 layers), the 3-layer MLP projector on the
concatenated 2176 features, Llama-2 7B (32 layers, d 4096, 32 heads of 128, MLP 11008,
vocab 32000), a 26-token prompt (assumed). The default is the autoregressive model: one
prefill of 256 image + 26 text tokens and 7 action-token decode steps. Variants: OFT
parallel decoding (prefill with 56 action slots + a regression head, shapes unverified),
one image or two (LIBERO).

Route: RMSNorm weights folded into the next GEMM, K / V channel-major (``cm_out``), the
decode steps append to the cache (``cache_write``, one token by the row when cheaper),
SwiGLU fused into the down GEMM (``gated``), RoPE q token-major and k channel-major.
[E] The OFT head's layer norm over 28672 features is the pinned formula extrapolated
(``layernorm_rows`` takes 4096 features) and its fc1 in 28672 is two calls of 14336 (``gemm_tm``
takes 16384), the second seeded by the first.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Model,
    cdiv,
    cycles_of,
    embedding_cycles,
    rope_cm_cycles,
    rope_cycles,
)

ID = "openvla"
TITLE = "OpenVLA-7B (autoregressive, 1 image, 7 action tokens)"
DOCS_M = 16672
PORTED_M = 16613
DOCS_NOTE = "docs AR figure predates the one-token K / V append by the row (cm_row, about 130 k cycles saved on each of the 448 decode K / V projections, -58 M); the ViT attentions now take attn_*_tm at head dim 64 (-1 M an image; OFT 19,145 M and 34,345 M against 19,146 M and 34,347 M)"
VARIANTS = {"oft_1img": "OFT parallel decode, 1 image", "oft_2img": "OFT parallel decode, 2 images"}

W, H, D, MLP, V = 4096, 32, 128, 11008, 32000
TXT, SLOTS, STEPS = 26, 56, 7
_BR = dict(has_bias=True, has_residual=True)


def _vit_layer(m: Model, n: int, dims: tuple[int, int, int, int, int]) -> None:
    t, w, h, d, mlp = dims
    m.ln("LayerNorm 1", n, t, w)
    m.gemm(f"q_proj {w}->{w} +b", (t, w, w), n, has_bias=True)
    for nm in ("k_proj +b, K^T", "v_proj +b, V^T"):
        m.gemm(nm, (t, w, w), n, has_bias=True, cm_out=True)
    m.attn(f"{h}x{d}, {t}x{t}", Att(h, d, t, t), n)
    m.gemm("out_proj +b +res", (t, w, w), n, **_BR)
    m.ln("LayerNorm 2", n, t, w)
    m.gemm(f"fc1 {w}->{mlp} +b gelu(erf)", (t, w, mlp), n, has_bias=True, act_out=4)
    m.gemm(f"fc2 {mlp}->{w} +b +res", (t, mlp, w), n, **_BR)


def _vision(m: Model, images: int) -> None:
    m.at("DINOv2 ViT-L/14 (261 tokens)")
    _vit_layer(m, 23 * images, (261, 1024, 16, 64, 4096))
    m.gemm("patch embed 588->1024 +b +pos(res)", (256, 588, 1024), images, **_BR)
    m.at("SigLIP so400m/14 (256 tokens)")
    _vit_layer(m, 26 * images, (256, 1152, 16, 72, 4304))
    m.gemm("patch embed 588->1152 +b +pos(res)", (256, 588, 1152), images, **_BR)
    m.at("MLP projector")
    m.gemm("fc1 2176->8704 +b gelu", (256, 2176, 8704), images, has_bias=True, act_out=4)
    m.gemm("fc2 8704->4096 +b gelu", (256, 8704, 4096), images, has_bias=True, act_out=4)
    m.gemm("fc3 4096->4096 +b", (256, 4096, 4096), images, has_bias=True)


def _llama_layer(m: Model, n: int, lq: int, lk: int, off: int | None = None, masked=True) -> None:
    """``n`` layer instances, ``lq`` queries over ``lk`` keys; ``off`` = key offset of a decode append."""
    kw = {}
    if off is None:
        tiles, suffix = cdiv(lq, 128), " (KV cache)"
    else:
        tiles = (off + lq - 1) // 128 - off // 128 + 1
        kw = dict(cache_write=True, key_offset=off, cache_keys=lk)
        suffix = f" appended at key {off}"
    m.rms("input RMSNorm (w folded)", n, lq, W, weight=False)
    m.gemm("q_proj 4096->4096", (lq, W, W), n)
    for c in "KV":
        m.gemm(f"{c.lower()}_proj 4096->4096, {c}^T{suffix}", (lq, W, W), n, cm_out=True, **kw)
    m.add("RoPE q (32x128)", "rope_tm", n, rope_cycles(lq, W))
    m.add(f"RoPE k (32x128 cm, {tiles} tile(s))", "rope", n, rope_cm_cycles(H, D, tiles))
    m.attn(f"32x128 MHA, {lq}x{lk}" + (" masked" if masked else ""), Att(H, D, lq, lk, masked), n)
    m.gemm("o_proj 4096->4096 +res", (lq, W, W), n, has_residual=True)
    m.rms("post-attention RMSNorm (w folded)", n, lq, W, weight=False)
    m.gemm("gate|up 4096->2x11008 (fused)", (lq, W, 2 * MLP), n)
    m.gemm("down 11008->4096, silu(g)*u in, +res", (lq, MLP, W), n, has_residual=True, gated=True)


def _lm_head(m: Model, calls: int = 1) -> None:
    m.rms("final RMSNorm (w folded), last token", calls, 1, W, weight=False)
    m.gemm("lm_head 4096->32000 (last token)", (1, W, V), calls)


def _prefill(m: Model, n_tok: int, tag: str) -> None:
    m.at(f"Llama-2-7B prefill ({n_tok} tokens{tag})")
    _llama_layer(m, 32, n_tok, n_tok)
    _lm_head(m)


def _decode(m: Model, p: int) -> None:
    m.at(f"Llama-2-7B decode, {STEPS} steps lq=1 (keys {p + 1}..{p + STEPS})")
    for j in range(1, STEPS + 1):
        _llama_layer(m, 32, 1, p + j, off=p + j - 1, masked=False)
    _lm_head(m, STEPS)


def _oft_head(m: Model, chunk: int = 8) -> None:
    """[E] OFT regression head: shapes from memory, in = 7 * 4096."""
    ln = cycles_of("normalize", "layernorm_rows")
    m.at("OFT action head (UNVERIFIED shapes), 8 chunk rows")
    m.add(
        "LayerNorm 28672 (extrapolated) [E]",
        "layernorm_rows (extrap.)",
        1,
        ln(chunk, 28672),
        0,
        " [E]",
    )
    m.gemm("fc1a 14336->4096", (chunk, 14336, W))
    m.gemm("fc1b 14336->4096 +res relu", (chunk, 14336, W), has_residual=True, act_out=3)
    for _ in range(2):
        m.ln("block LN", 1, chunk, W)
        m.gemm("block fc 4096->4096 relu", (chunk, W, W), act_out=3)
    m.ln("LN", 1, chunk, W)
    m.gemm("fc2 4096->7 +b", (chunk, W, 7), has_bias=True)


def _gather(m: Model, steps: int = 0) -> None:
    m.at("Token-embedding gather (gather_rows)")
    m.add(f"prompt token embedding gather ({TXT} rows, 15 a call)", "gather_rows", 1,
          embedding_cycles(TXT, W))  # fmt: skip
    if steps:
        m.add("decode-step token embedding (1 row)", "gather_rows", steps, embedding_cycles(1, W))


def build() -> Model:
    m = Model(TITLE)
    _vision(m, 1)
    _gather(m, STEPS)
    p = 256 + TXT
    _prefill(m, p, ", 256 img + 26 text")
    _decode(m, p)
    return m


def _oft(images: int) -> Model:
    m = Model(f"OpenVLA-OFT parallel decode, {images} image(s)")
    _vision(m, images)
    _gather(m)
    _prefill(m, images * 256 + TXT + SLOTS, f", {images * 256} img + 26 text + 56 slots")
    _oft_head(m)
    return m


def oft_1img() -> Model:
    return _oft(1)


def oft_2img() -> Model:
    return _oft(2)
