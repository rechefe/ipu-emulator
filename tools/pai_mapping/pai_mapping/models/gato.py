"""Gato 79M (Reed et al. 2022), the steady control step, FP32, 1 GHz. [M].

Config from memory (the paper PDF was unreadable to the fetch tool; sizes cross-checked against arXiv 2205.06175 Table 5). Table 5 lists the FFN
activation as GEGLU, but the 79M parameter count fits a plain 2-matrix FFN (8 x 7.1M + 25.4M
embeddings = 82M; GEGLU would be about 100M), so the mapping keeps the 2-matrix GELU FFN: 8 layers, d 768, FFN 3072
(erf GELU, a plain 2-matrix FFN), 24 heads x 32 (native head dim 32), pre-LN GPT, vocabulary 33024 (32000 + 1024 action
bins), context 1024, tied logits. Assumed where the paper is silent: an observation is 36 image
patches + 8 proprio tokens + 1 separator = 45 tokens; the per-patch ResNet-v2 block is
GN - GELU - conv3x3 3 -> 64, 1x1 shortcut, GN - GELU - conv3x3 64 -> 64 + residual, 16x16 average
pool, Linear 64 -> 768 (C = 64 is a guess). GELU after the GroupNorm is costed as the kernel's silu
(same cycles). Position embeddings, tokenisation and sampling are on the host.

Default ``build()``: the steady step = 36 patch ResNets + patch embed + obs append (45 tokens over
the 1024-key cache) + 7 decode passes. Variants: ``a12`` (12 action tokens), ``prefill`` (one
1024-token pass), ``prefill4`` (four query chunks: the memory-feasible form).

Route: ``gemm_tm`` (K^T / V^T cache appends), ``attn_*_hd`` at head dim 32, ``attn_decode_hd`` at
one query, the patch convs on the ``Conv`` router, ``groupnorm_mish_tm``, ``gather_rows`` for the
token embedding (15 rows a call).
"""

from __future__ import annotations

from pai_mapping.core import (
    Att,
    Conv,
    Model,
    cycles_of,
    gn_cycles,
    kernel_test,
)

ID = "gato"
TITLE = "Gato-79M steady step (7 action tokens)"
VARIANTS = {
    "a12": "steady step, 12 action tokens",
    "prefill": "prefill, one 1024-token pass",
    "prefill4": "prefill, four query chunks",
}

L, W, H, HD, FF, V, CTX = 8, 768, 24, 32, 3072, 33024, 1024
NOBS, OFF = 45, 640  # observation tokens; ring offset of the append in the 1024-key cache
PATCHES, C = 36, 64


def _layer(m: Model, shape: tuple[int, int, int | None], calls: int, masked: bool = True) -> None:
    """One transformer layer for ``lq`` new tokens over ``lk`` keys (``off`` None: prefill writes the cache)."""
    lq, lk, off = shape
    hw = H * HD
    kv = (
        {"cm_out": True}
        if off is None
        else dict(cm_out=True, cache_write=True, key_offset=off, cache_keys=lk)
    )
    m.ln("LayerNorm 1", calls, lq, W)
    m.gemm(f"q_proj 768->{hw} +b", (lq, W, hw), calls, has_bias=True)
    m.gemm("k_proj, K^T", (lq, W, hw), calls, has_bias=True, **kv)
    m.gemm("v_proj, V^T", (lq, W, hw), calls, has_bias=True, **kv)
    if lq == 1:
        macs = H * lk * HD
        cyc = cycles_of("attention", "attn_decode_hd")(H, H, HD, lk)
        m.add(
            "attention (decode: scores + softmax + P V fused)", "attn_decode_hd", calls, cyc, macs
        )
    else:
        m.attn(f"attention {H}x{HD} {lq}x{lk}", Att(H, HD, lq, lk, masked), calls)
    m.gemm(f"out_proj {hw}->768 +b +res", (lq, hw, W), calls, has_bias=True, has_residual=True)
    m.ln("LayerNorm 2", calls, lq, W)
    m.gemm("fc1 768->3072 +b gelu(erf)", (lq, W, FF), calls, has_bias=True, act_out=4)
    m.gemm("fc2 3072->768 +b +res", (lq, FF, W), calls, has_bias=True, has_residual=True)


def _head(m: Model, calls: int = 1) -> None:
    m.ln("final LayerNorm, last token", calls, 1, W)
    m.gemm("lm_head 768->33024 (tied emb.)", (1, W, V), calls)


def _resnet_patch(m: Model) -> None:
    t = 256
    m.add("GN1(3ch,1 grp)+GELU [silu]", "groupnorm_mish_tm", PATCHES, gn_cycles(3, t, 1))
    m.conv("conv3x3 3->C", Conv(3, C, 16, 16), PATCHES)
    m.conv("shortcut 1x1 3->C", Conv(3, C, 16, 16, 1), PATCHES)
    m.add("GN2(C)+GELU [silu]", "groupnorm_mish_tm", PATCHES, gn_cycles(C, t, 8))
    m.conv("conv3x3 C->C +res(shortcut)", Conv(C, C, 16, 16, res=1), PATCHES)
    pool = cycles_of("pooling", "global_avgpool_tm")(t, C)
    m.add("global avg pool 16x16", "global_avgpool_tm", PATCHES, pool, t * C)
    m.gemm(
        "patch proj C->768 +b +pos(res), 36 patches",
        (PATCHES, C, W),
        has_bias=True,
        has_residual=True,
    )


def _embed(m: Model, tokens: int, calls: int = 1) -> None:
    emb = kernel_test("linear", "gather_rows").embedding_cost(tokens, W)[1]
    m.add(f"token embedding gather ({tokens} tokens)", "gather_rows", calls, emb)


def _steady(actions: int) -> Model:
    m = Model(f"Gato steady step, {actions} action tokens")
    m.at("ResNet patches + embed")
    _resnet_patch(m)
    m.at("obs append")
    _embed(m, 9)
    _layer(m, (NOBS, CTX, OFF), L)
    _head(m)
    m.at("decode passes")
    _embed(m, 1, actions)
    _layer(m, (1, CTX, OFF + NOBS), L * actions, masked=False)
    _head(m, actions - 1)
    return m


def build() -> Model:
    return _steady(7)


def a12() -> Model:
    return _steady(12)


def _prefill(chunks: int) -> Model:
    m = Model(f"Gato prefill 1024 in {chunks} chunk(s)").at("prefill")
    _embed(m, CTX)
    q = CTX // chunks
    for j in range(chunks):
        _layer(m, (q, q * (j + 1), None), L)
    _head(m)
    return m


def prefill() -> Model:
    return _prefill(1)


def prefill4() -> Model:
    return _prefill(4)
