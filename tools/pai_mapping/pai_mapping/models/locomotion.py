"""Locomotion control step, batch 1, one IPU at 1 GHz (50 Hz policies).

A. Radosavovic et al. 2024 causal transformer, KV-cache decode of one new token over a 16-step
window: 4 blocks, 4 heads x 48, d 192, MLP ratio 2, stem MLP [512, 512] -> 192, head MLP
[256, 128] -> 24 (16 joint targets + 8 gains); the observation size (64) is an estimate [E],
ReLU / GELU recalled [M]. The default build.
B. legged_gym ANYmal actor MLP 235 -> 512 -> 256 -> 128 -> 12, ELU (``mlp_rough``), and the
flat-terrain 48-observation twin (``mlp_flat``).
C. GRU-256 policy [M] (``gru``), observation 48.

Route: ``gemm_tm`` at one token (ELU is ``act_out`` 6, fused), the K / V append as a one-token
``cm_out`` cache write, ``layernorm_rows``, the head-dim-48 ``_hd`` attention pair at lq 1,
``rnn_cell_tm`` for the GRU.
"""

from __future__ import annotations

from pai_mapping.core import Att, Model, cycles_of

ID = "locomotion"
TITLE = "Locomotion transformer policy (KV-cache step, batch 1)"
DOCS_M = 0.0204
PORTED_M = 0.0204
DOCS_NOTE = ""
VARIANTS = {
    "mlp_rough": "legged_gym MLP, 235 observations",
    "mlp_flat": "legged_gym MLP, 48 observations",
    "gru": "GRU-256 policy",
}

D, H, HD, FF, CTX, OBS, NOUT = 192, 4, 48, 384, 16, 64, 24


def _mlp(m: Model, obs: int) -> None:
    m.at("actor")
    m.gemm(f"actor {obs}->512 +b ELU", (1, obs, 512), has_bias=True, act_out=6)
    m.gemm("actor 512->256 +b ELU", (1, 512, 256), has_bias=True, act_out=6)
    m.gemm("actor 256->128 +b ELU", (1, 256, 128), has_bias=True, act_out=6)
    m.gemm("actor 128->12 +b", (1, 128, 12), has_bias=True)


def build() -> Model:
    m = Model(TITLE).at("transformer")
    m.gemm("stem 64->512 +b relu", (1, OBS, 512), has_bias=True, act_out=3)
    m.gemm("stem 512->512 +b relu", (1, 512, 512), has_bias=True, act_out=3)
    m.gemm("stem 512->192 +b (+pos on host)", (1, 512, D), has_bias=True)
    kv = dict(
        has_bias=True, cm_out=True, cache_write=True, key_offset=CTX - 1, cache_keys=CTX, cm_row=1
    )
    for layer in range(4):
        t = f"L{layer}"
        m.ln(f"{t} LayerNorm1 (T=1)", 1, 1, D)
        m.gemm(f"{t} q 192->192 +b", (1, D, D), has_bias=True)
        m.gemm(f"{t} k 192->192 K^T append", (1, D, D), **kv)
        m.gemm(f"{t} v 192->192 V^T append", (1, D, D), **kv)
        m.attn(f"{t} 4x48, lq1 lk16", Att(H, HD, 1, CTX))
        m.gemm(f"{t} o 192->192 +b +res", (1, D, D), has_bias=True, has_residual=True)
        m.ln(f"{t} LayerNorm2 (T=1)", 1, 1, D)
        m.gemm(f"{t} fc1 192->384 +b gelu", (1, D, FF), has_bias=True, act_out=4)
        m.gemm(f"{t} fc2 384->192 +b +res", (1, FF, D), has_bias=True, has_residual=True)
    m.ln("final LayerNorm (T=1)", 1, 1, D)
    m.gemm("head 192->256 +b relu", (1, D, 256), has_bias=True, act_out=3)
    m.gemm("head 256->128 +b relu", (1, 256, 128), has_bias=True, act_out=3)
    m.gemm("head 128->24 +b", (1, 128, NOUT), has_bias=True)
    return m


def mlp_rough() -> Model:
    m = Model("legged_gym MLP, 235 obs")
    _mlp(m, 235)
    return m


def mlp_flat() -> Model:
    m = Model("legged_gym MLP, 48 obs")
    _mlp(m, 48)
    return m


def gru() -> Model:
    m = Model("GRU-256 policy").at("actor")
    m.gemm("GRU gates [x|h] 304->1024 +b", (1, 304, 1024), has_bias=True)
    m.add(
        "GRU cell (batch 1, H256)",
        "rnn_cell_tm",
        1,
        cycles_of("elementwise", "rnn_cell_tm")(1, 256, False, True),
    )
    m.gemm("head 256->128 +b ELU", (1, 256, 128), has_bias=True, act_out=6)
    m.gemm("head 128->12 +b", (1, 128, 12), has_bias=True)
    return m
