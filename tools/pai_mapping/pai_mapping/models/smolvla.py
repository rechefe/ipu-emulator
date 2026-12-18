"""SmolVLA (SigLIP-B/16 + SmolVLM2 prefix + flow-matching action expert), one action chunk, FP32, 1 GHz.

Config (``lerobot/smolvla_base`` and ``SmolVLM2-500M-Video-Instruct`` ``config.json``): 3 cameras of 512 x 512 as 1024 patches each through a 12-layer SigLIP (d 768, 12 heads
of 64, MLP 3072), a pixel-shuffle connector 12288 -> 960 (64 tokens a camera), a 16-layer
SmolLM2 prefix (d 960, 15 / 5 heads of 64, MLP 2560) over 241 tokens (192 image + 48 text + 1
state), a 16-layer action expert (d 720, MLP 2048, 15 / 5 heads of 64; 8 self-attention layers
over the prefix cache + 50 action tokens, 8 cross-attention layers over the 241 prefix keys),
10 flow steps, chunk of 50.

Route: RMSNorm weights folded into the next GEMM, K / V channel-major (``cm_out``), the expert's
self-attention appends its K / V to the prefix cache (``cache_write``), SwiGLU fused into the down
GEMM (``gated``), RoPE q token-major (shift path) and k channel-major, attention on attn_*_tm
with 15 / 5 grouped heads. The cross-attention K / V over the prefix are hoisted out of the
step loop.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Model,
    embedding_cycles,
    rope_cm_cycles,
    rope_tm_cycles,
)

ID = "smolvla"
TITLE = "SmolVLA (3 cameras, action chunk of 50)"

P, T, STEPS = 241, 50, 10
_BR = dict(has_bias=True, has_residual=True)


def _siglip(m: Model) -> None:
    t, w, n = 1024, 768, 12 * 3
    m.at("SigLIP (3 cameras)")
    # the learned position embedding rides in as the seed: pos_emb + b (has_residual)
    m.gemm("patch embed (im2col on host) 768->768 +b +pos_emb", (t, w, w), 3, **_BR)
    m.ln("LayerNorm 1", n, t, w)
    m.gemm("q_proj 768->768 +b", (t, w, w), n, has_bias=True)
    for nm in ("k_proj (bias folded), K^T", "v_proj (bias folded), V^T"):
        m.gemm(nm, (t, w, w), n, cm_out=True)
    m.attn("12 heads 1024x1024", Att(12, 64, t, t), n)
    m.gemm("out_proj 768->768 +b +residual", (t, w, w), n, **_BR)
    m.ln("LayerNorm 2", n, t, w)
    m.gemm("fc1 768->3072 +b, gelu_tanh", (t, w, 3072), n, has_bias=True, act_out=2)
    m.gemm("fc2 3072->768 +b +residual", (t, 3072, w), n, **_BR)
    m.ln("post LayerNorm", 3, t, w)
    m.at("Connector")
    m.gemm("modality projection 12288->960 (64 tokens a camera)", (64, 12288, 960), 3)
    m.at("Text embedding gather")
    m.add("gather_rows, 48 tokens dim 960 (15 a call)", "gather_rows", 1, embedding_cycles(48, 960))


def _vlm(m: Model) -> None:
    n, w = 16, 960
    m.at("VLM prefix (16 layers)")
    m.rms("input RMSNorm (w folded)", n, P, w, weight=False)
    m.gemm("q_proj 960->960", (P, w, w), n)
    for c in "kv":
        m.gemm(f"{c}_proj 960->320, {c.upper()}^T (KV cache)", (P, w, 320), n, cm_out=True)
    m.add("RoPE q (15 heads, in place)", "rope_tm", n, rope_tm_cycles(P, w, 64))
    m.add("RoPE k (5 heads, channel-major)", "rope", n, rope_cm_cycles(5, 64, 2))
    m.attn("15/5 241x241 masked", Att(15, 64, P, P, masked=True, kv_heads=5), n)
    m.gemm("o_proj 960->960 +residual", (P, w, w), n, has_residual=True)
    m.rms("post-attention RMSNorm (w folded)", n, P, w, weight=False)
    m.gemm("gate|up 960->2x2560 (fused)", (P, w, 2 * 2560), n)
    m.gemm(
        "down 2560->960, silu(g)*u in, +residual", (P, 2560, w), n, has_residual=True, gated=True
    )
    m.at("Expert cross K/V (hoisted)")
    for c in "KV":
        m.gemm(
            f"{c.lower()}_proj 320->320 over 241 prefix tokens, {c}^T",
            (P, 320, 320),
            8,
            cm_out=True,
        )


def _expert(m: Model) -> None:
    n, w = STEPS * 8, 720
    m.at("Expert, 10 steps x 16 layers")

    def common() -> None:
        m.rms("input RMSNorm (w folded)", n, T, w, weight=False)
        m.gemm("q_proj 720->960", (T, w, 960), n)
        m.add("RoPE q (in place)", "rope_tm", n, rope_tm_cycles(T, 960, 64))

    def tail() -> None:
        m.gemm("o_proj 960->720 +residual", (T, 960, w), n, has_residual=True)
        m.rms("post-attention RMSNorm (w folded)", n, T, w, weight=False)
        m.gemm("gate|up 720->2x2048 (fused)", (T, w, 2 * 2048), n)
        m.gemm("down 2048->720, silu(g)*u in, +residual", (T, 2048, w), n, has_residual=True,
               gated=True)  # fmt: skip

    common()
    for c in "kv":
        m.gemm(f"{c}_proj 720->320, appended to the KV cache at 241..290", (T, w, 320), n,
               cm_out=True, cache_write=True, key_offset=P, cache_keys=P + T)  # fmt: skip
    m.add(
        "RoPE k over the 3 cache tiles (prefix cos=1, sin=0)", "rope", n, rope_cm_cycles(5, 64, 3)
    )
    m.attn("self 15/5, 50x291, causal + prefix", Att(15, 64, T, P + T, masked=True, kv_heads=5), n)
    tail()
    common()
    m.attn("cross 15/5, 50x241", Att(15, 64, T, P, kv_heads=5), n)
    tail()
    s = STEPS
    m.gemm("action_in_proj 32->720 +b", (T, 32, w), s, has_bias=True)
    m.gemm("action_time_mlp_in 1440->720 +b, silu", (T, 2 * w, w), s, has_bias=True, act_out=1)
    m.gemm("action_time_mlp_out 720->720 +b", (T, w, w), s, has_bias=True)
    m.rms("final RMSNorm", s, T, w, weight=False)
    m.gemm("action_out_proj 720->32 +b", (T, w, 32), s, has_bias=True)


def build() -> Model:
    m = Model(TITLE)
    _siglip(m)
    _vlm(m)
    _expert(m)
    return m
