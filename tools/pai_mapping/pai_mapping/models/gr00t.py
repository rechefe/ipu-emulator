"""GR00T N1.5 (3B), one camera, FP32, 1 GHz.

Config (``nvidia/GR00T-N1.5-3B`` and ``Qwen/Qwen3-1.7B`` ``config.json``): Eagle-2.5 VLM = SigLIP-2 so400m/14 (27 layers, 256 patches a camera, pixel shuffle to 64
tokens, LayerNorm(4608) + Linear 4608 -> 2048 connector) + the first 12 of Qwen3-1.7B's 28
layers (d 2048, 16 / 8 heads of 128, QK-norm, MLP 6144, causal), 40 text tokens (chat template
+ prompt, assumed), so the VLM and the DiT cross-attention see L = 104 tokens. Action head:
vlln, state encoder, 4 vl_self_attention layers (d 2048, 32 heads of 64, MLP 8192), a flow-matching DiT
of 16 layers (8 cross-attention, 8 self-attention; d 1536, 32 heads of 48, MLP 6144, adaLN), 4
flow steps over 49 tokens (state + 16 actions + future tokens), horizon 16. The cross-attention
K / V depend on the VLM tokens only and are hoisted out of the step loop.

Route: gemm_tm with K / V channel-major, the norms' weights folded where a GEMM follows, adaLN as
layernorm_rows with a modulated gamma / beta, QK-norm as rmsnorm_rows on [n x 16, 128] rows (q)
and channel-major rmsnorm (k), RoPE on rope_tm (shift path) and rope (channel-major),
SwiGLU on the gated down GEMM. LayerNorm(4608) is `layernorm_rows` at 36 tiles, past the 4096
features the kernel's cases cover: its own formula.
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Model,
    cdiv,
    embedding_cycles,
    gated_residual_cycles,
    rmsnorm_cm_cycles,
    rope_cm_cycles,
    rope_tm_cycles,
)

ID = "gr00t"
TITLE = "GR00T N1.5 (1 camera, 4 flow steps)"

CAMS, TXT, IMG_TOK = 1, 40, 64
L = CAMS * IMG_TOK + TXT
STEPS, T_DIT, HORIZON = 4, 49, 16
_BR = dict(has_bias=True, has_residual=True)


def _siglip(m: Model, t: int = 256, w: int = 1152, h: int = 16, d: int = 72, mlp: int = 4304):
    m.at(f"SigLIP-2 so400m/14 ({CAMS} cam)")
    n = 27 * CAMS
    m.ln("LayerNorm 1", n, t, w)
    m.gemm("q_proj 1152->1152 +b", (t, w, w), n, has_bias=True)
    for nm in ("k_proj +b, K^T", "v_proj +b, V^T"):
        m.gemm(nm, (t, w, w), n, has_bias=True, cm_out=True)
    m.attn("16x72, 256x256", Att(h, d, t, t), n)
    m.gemm("out_proj +b +res", (t, w, w), n, **_BR)
    m.ln("LayerNorm 2", n, t, w)
    m.gemm("fc1 1152->4304 +b gelu_tanh", (t, w, mlp), n, has_bias=True, act_out=2)
    m.gemm("fc2 4304->1152 +b +res", (t, mlp, w), n, **_BR)
    m.gemm("patch embed 588->1152 +b +pos-emb(res), host im2col", (t, 588, w), CAMS, **_BR)
    m.ln("post LayerNorm", CAMS, t, w)


def _connector(m: Model) -> None:
    m.at("Pixel shuffle + MLP connector")
    m.ln("connector LayerNorm(4608) after pixel shuffle", CAMS, IMG_TOK, 4608)
    m.gemm("connector Linear 4608->2048 +b", (IMG_TOK, 4608, 2048), CAMS, has_bias=True)


def _qwen(m: Model, n: int = L, w: int = 2048, h: int = 16, kv: int = 8, d: int = 128) -> None:
    mlp, c = 6144, 12
    m.at(f"Qwen3-1.7B LLM, 12 of 28 layers ({n} tokens)")
    m.rms("input RMSNorm (w folded)", c, n, w, weight=False)
    m.gemm("q_proj 2048->2048", (n, w, h * d), c)
    for nm in ("k_proj 2048->1024, K^T", "v_proj 2048->1024, V^T"):
        m.gemm(nm, (n, w, kv * d), c, cm_out=True)
    m.rms("q-norm (rmsnorm_rows on [n*16, 128])", c, n * h, d)
    m.add("k-norm (8 KV heads, channel-major)", "rmsnorm cm", c * 8, rmsnorm_cm_cycles(d, n))
    m.add("RoPE q (16x128)", "rope_tm", c, rope_tm_cycles(n, h * d, d))
    m.add("RoPE k (8x128, channel-major)", "rope", c, rope_cm_cycles(kv, d, cdiv(n, 128)))
    m.attn(f"16/8x128, {n}x{n} causal", Att(h, d, n, n, masked=True, kv_heads=kv), c)
    m.gemm("o_proj 2048->2048 +res", (n, h * d, w), c, has_residual=True)
    m.rms("post-attention RMSNorm (w folded)", c, n, w, weight=False)
    m.gemm("gate|up 2048->2x6144 (fused)", (n, w, 2 * mlp), c)
    m.gemm("down 6144->2048, silu(g)*u in, +res", (n, mlp, w), c, has_residual=True, gated=True)


def _action_once(m: Model, n: int = L, w: int = 2048, h: int = 32, d: int = 64, mlp: int = 8192):
    c = 4
    m.at("Action head, once a chunk")
    m.ln("vlln LayerNorm(2048)", 1, n, 2048)
    m.gemm("state enc L1 64->1024 +b relu (1 token)", (1, 64, 1024), has_bias=True, act_out=3)
    m.gemm("state enc L2 1024->1536 +b (1 token)", (1, 1024, 1536), has_bias=True)
    m.ln("LayerNorm 1", c, n, w)
    m.gemm("q_proj 2048->2048 +b", (n, w, w), c, has_bias=True)
    for nm in ("k_proj +b, K^T", "v_proj +b, V^T"):
        m.gemm(nm, (n, w, w), c, has_bias=True, cm_out=True)
    m.attn(f"32x64, {n}x{n} key-pad", Att(h, d, n, n, masked=True), c)
    m.gemm("out_proj +b +res", (n, w, w), c, **_BR)
    m.ln("LayerNorm 3", c, n, w)
    m.gemm("ff1 2048->8192 +b gelu_tanh", (n, w, mlp), c, has_bias=True, act_out=2)
    m.gemm("ff2 8192->2048 +b +res", (n, mlp, w), c, **_BR)
    for nm in ("cross k_proj 2048->1536 +b, K^T", "cross v_proj 2048->1536 +b, V^T"):
        m.gemm(nm + " (hoisted)", (n, 2048, 1536), 8, has_bias=True, cm_out=True)


def _dit(m: Model, w: int = 1536, h: int = 32, d: int = 48, mlp: int = 6144) -> None:
    m.at(f"Flow-matching DiT, {STEPS} steps ({T_DIT} tokens, 16 layers)")
    t = T_DIT
    for cross in (True, False):
        n = 8 * STEPS
        kind = "cross" if cross else "self"
        lk = L if cross else t
        m.gemm(
            f"{kind}: adaLN dense 1536->3072 +b (1 token; scale+1 in bias)",
            (1, w, 2 * w),
            n,
            has_bias=True,
        )
        m.ln(f"{kind}: norm1 adaLN (layernorm_rows gamma=1+scale beta=shift)", n, t, w)
        m.gemm(f"{kind}: q_proj 1536->1536 +b", (t, w, w), n, has_bias=True)
        if not cross:
            m.gemm("self: k_proj +b, K^T", (t, w, w), n, has_bias=True, cm_out=True)
            m.gemm("self: v_proj +b, V^T", (t, w, w), n, has_bias=True, cm_out=True)
        m.attn(f"{kind} 32x48, {t}x{lk}" + (" key-pad" if cross else ""),
               Att(h, d, t, lk, masked=cross), n)  # fmt: skip
        m.gemm(f"{kind}: out_proj 1536->1536 +b +res", (t, w, w), n, **_BR)
        m.ln(f"{kind}: norm3 LayerNorm (affine)", n, t, w)
        m.gemm(f"{kind}: ff1 1536->6144 +b gelu_tanh", (t, w, mlp), n, has_bias=True, act_out=2)
        m.gemm(f"{kind}: ff2 6144->1536 +b +res", (t, mlp, w), n, **_BR)
    n, hz = STEPS, HORIZON
    m.gemm("timestep MLP 256->1536 +b silu (1 token)", (1, 256, w), n, has_bias=True, act_out=1)
    m.gemm(
        "timestep MLP 1536->1536 +b, silu(temb) (1 token)", (1, w, w), n, has_bias=True, act_out=1
    )
    m.gemm("action enc W1 32->1536 +b", (hz, 32, w), n, has_bias=True)
    m.gemm("action enc W2 [a|tau] 3072->1536 +b swish", (hz, 3072, w), n, has_bias=True, act_out=1)
    m.gemm("action enc W3 1536->1536 +b +pos-emb(res)", (hz, w, w), n, **_BR)
    m.gemm("final adaLN dense (proj_out_1) 1536->3072 +b (1 token)", (1, w, 3072), n, has_bias=True)
    m.ln("norm_out adaLN, last 16 tokens", n, hz, w)
    m.gemm("proj_out_2 1536->1024 +b, last 16 tokens", (hz, w, 1024), n, has_bias=True)
    m.gemm("action dec L1 1024->1024 +b relu", (hz, 1024, 1024), n, has_bias=True, act_out=3)
    m.gemm("action dec L2 1024->32 +b", (hz, 1024, 32), n, has_bias=True)
    m.add("flow Euler update x += dt*v (gate = dt)", "gated_residual_rows", n,
          gated_residual_cycles(hz, 32))  # fmt: skip


def build() -> Model:
    m = Model(TITLE)
    _siglip(m)
    _connector(m)
    _qwen(m)
    _action_once(m)
    _dit(m)
    m.at(f"Text-token embedding gather ({TXT} tokens, dim 2048)")
    m.add("embedding rows (15 a call)", "gather_rows", 1, embedding_cycles(TXT, 2048))
    return m
