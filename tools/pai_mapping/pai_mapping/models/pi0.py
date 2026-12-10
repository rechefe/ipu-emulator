"""pi0 (PaliGemma-3B prefix + Gemma-300M flow-matching action expert), FP32, 1 GHz. [M].

Config (openpi): SigLIP so400m (27 layers, d 1152, 16 heads of 72, MLP 4304, 256 tokens a
camera, 3 cameras), Gemma-2B prefix (18 layers, d 2048, MLP 16384, 8 query heads / 1 KV head
of 256), Gemma-300M expert (18 layers, d 1024, MLP 4096, 8 / 1 heads of 256), 10 flow steps,
chunk of 50. pi0: prefix 816 tokens (768 image + 48 text), suffix 51 (state token + 50
actions). pi0.5 (variant ``pi05``): prefix 968 (768 + 200 text with the discrete state),
suffix 50, adaRMS norms in the expert.

Route: weights of RMSNorm folded into the next GEMM, K / V channel-major (``cm_out``), the
expert appends its K / V to the prefix cache (``cache_write``), gelu_tanh(gate) * up fused
into the down GEMM (``gated``), RoPE on q token-major and on k channel-major.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Model,
    cdiv,
    embedding_cycles,
    gated_residual_cycles,
    rope_cm_cycles,
    rope_cycles,
)

ID = "pi0"
TITLE = "pi0 (3 cameras, 10 flow steps, chunk of 50)"
DOCS_M = 17316
PORTED_M = 17316
DOCS_NOTE = ""
VARIANTS = {"pi05": "pi0.5 (adaRMS expert, 968-token prefix)"}

SIGLIP = "SigLIP so400m, 3 cameras"
PREFIX = "Gemma-2B prefix"
EXPERT = "Gemma-300M expert, 10 flow steps"
STEPS, CHUNK = 10, 50
_BR = dict(has_bias=True, has_residual=True)


def _siglip(m: Model, t: int = 256, w: int = 1152, h: int = 16, d: int = 72, mlp: int = 4304):
    m.at(SIGLIP)
    n = 27 * 3
    m.ln("LayerNorm 1", n, t, w)
    m.gemm("q_proj 1152->1152 +b", (t, w, w), n, has_bias=True)
    for nm in ("k_proj +b, K^T", "v_proj +b, V^T"):
        m.gemm(nm, (t, w, w), n, has_bias=True, cm_out=True)
    m.attn("16x72, 256x256", Att(h, d, t, t), n)
    m.gemm("out_proj +b +res", (t, w, w), n, has_bias=True, has_residual=True)
    m.ln("LayerNorm 2", n, t, w)
    m.gemm("fc1 1152->4304 +b gelu_tanh", (t, w, mlp), n, has_bias=True, act_out=2)
    m.gemm("fc2 4304->1152 +b +res", (t, mlp, w), n, has_bias=True, has_residual=True)
    m.gemm("patch embed 588->1152 +b +pos-emb(res), im2col on host", (t, 588, w), 3, **_BR)
    m.ln("post LayerNorm", 3, t, w)
    m.gemm("projection 1152->2048 +b", (t, w, 2048), 3, has_bias=True)


def _prefix(m: Model, p: int, w: int = 2048, h: int = 8, d: int = 256, mlp: int = 16384):
    n = 18
    m.at(PREFIX)
    m.rms("input RMSNorm (w folded)", n, p, w, weight=False)
    m.gemm("q_proj 2048->2048", (p, w, h * d), n)
    for nm in ("k_proj 2048->256, K^T (KV cache)", "v_proj 2048->256, V^T (KV cache)"):
        m.gemm(nm, (p, w, d), n, cm_out=True)
    m.add("RoPE q (8x256)", "rope_tm", n, rope_cycles(p, h * d))
    m.add("RoPE k (1x256, channel-major)", "rope", n, rope_cm_cycles(1, d, cdiv(p, 128)))
    m.attn(f"8/1x256, {p}x{p} masked", Att(h, d, p, p, masked=True, kv_heads=1), n)
    m.gemm("o_proj 2048->2048 +res", (p, h * d, w), n, has_residual=True)
    m.rms("post-attention RMSNorm (w folded)", n, p, w, weight=False)
    m.gemm("gate|up 2048->2x16384 (fused)", (p, w, 2 * mlp), n)
    m.gemm("down 16384->2048, gelu_tanh(g)*u in, +res", (p, mlp, w), n, has_residual=True,
           gated=True, gate_act=1)  # fmt: skip


def _expert_layer(m: Model, p: int, t: int, ada: bool, w: int = 1024, mlp: int = 4096):
    h, d, n = 8, 256, 18 * STEPS
    lk, off = p + t, p
    tiles = (off + t - 1) // 128 - off // 128 + 1

    def norm(name: str) -> None:
        if ada:
            m.rms(f"{name} (adaRMS modulate)", n, t, w, modulate=True)
        else:
            m.rms(f"{name} (w folded)", n, t, w, weight=False)

    def cond(name: str) -> None:
        m.gemm(f"adaRMS dense cond {name} 1024->3072 +b (1 token)", (1, w, 3 * w), n, has_bias=True)

    norm("input RMSNorm")
    if ada:
        cond("1")
    m.gemm("q_proj 1024->2048", (t, w, h * d), n)
    for nm in ("k_proj", "v_proj"):
        m.gemm(f"{nm} 1024->256, {nm[0].upper()}^T appended at key {off}", (t, w, d), n,
               cm_out=True, cache_write=True, key_offset=off, cache_keys=lk)  # fmt: skip
    m.add("RoPE q (8x256)", "rope_tm", n, rope_cycles(t, h * d))
    m.add(f"RoPE k over the {tiles} new cache tile(s)", "rope", n, rope_cm_cycles(1, d, tiles))
    m.attn(f"8/1x256, {t}x{lk} masked", Att(h, d, t, lk, masked=True, kv_heads=1), n)
    m.gemm("o_proj 2048->1024" + ("" if ada else " +res"), (t, h * d, w), n, has_residual=not ada)
    if ada:
        m.add("gated residual (attn)", "gated_residual_rows", n, gated_residual_cycles(t, w))
    norm("post-attention RMSNorm")
    if ada:
        cond("2")
    m.gemm("gate|up 1024->2x4096 (fused)", (t, w, 2 * mlp), n)
    m.gemm("down 4096->1024, gelu_tanh(g)*u in" + ("" if ada else ", +res"), (t, mlp, w), n,
           has_residual=not ada, gated=True, gate_act=1)  # fmt: skip
    if ada:
        m.add("gated residual (ffn)", "gated_residual_rows", n, gated_residual_cycles(t, w))


def _expert_io(m: Model, t: int, ada: bool, w: int = 1024):
    n = STEPS
    if not ada:
        m.gemm("action_in_proj 32->1024 +b", (CHUNK, 32, w), n, has_bias=True)
        m.gemm(
            "action_time_mlp_in 2048->1024 +b silu", (CHUNK, 2 * w, w), n, has_bias=True, act_out=1
        )
        m.gemm("action_time_mlp_out 1024->1024 +b", (CHUNK, w, w), n, has_bias=True)
        m.rms("final RMSNorm (w folded)", n, t, w, weight=False)
    else:
        for nm in ("time_mlp_in", "time_mlp_out"):
            m.gemm(f"{nm} 1024->1024 +b silu (1 token)", (1, w, w), n, has_bias=True, act_out=1)
        m.gemm("action_in_proj 32->1024 +b", (CHUNK, 32, w), n, has_bias=True)
        m.gemm("final-norm adaRMS dense 1024->3072 +b (1 token)", (1, w, 3 * w), n, has_bias=True)
        m.rms("final RMSNorm (adaRMS modulate)", n, t, w, modulate=True)
    m.gemm("action_out_proj 1024->32 +b", (CHUNK, w, 32), n, has_bias=True)
    m.add("flow Euler update x += dt*v (gate = dt)", "gated_residual_rows", n,
          gated_residual_cycles(CHUNK, 32))  # fmt: skip


def _build(ada: bool) -> Model:
    p, t = (968, 50) if ada else (816, 51)
    m = Model("pi0.5" if ada else TITLE)
    _siglip(m)
    m.at(f"text-token embedding gather ({p - 768} tokens, dim 2048)")
    m.add("embedding rows (15 a call)", "gather_rows", 1, embedding_cycles(p - 768, 2048))
    _prefix(m, p)
    if not ada:
        m.gemm("state_proj 32->1024 +b (once)", (1, 32, 1024), has_bias=True)
    m.at(EXPERT)
    _expert_layer(m, p, t, ada)
    _expert_io(m, t, ada)
    return m


def build() -> Model:
    return _build(False)


def pi05() -> Model:
    return _build(True)
