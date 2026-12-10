"""RDT-1B (thu-ml RoboticsDiffusionTransformer), 3 cameras x 2 frames, 5 diffusion steps, FP32, 1 GHz. [M].

Config (configs/base.yaml, models/rdt/blocks.py): hidden 2048, depth 28, 32 heads of 64,
RDTBlock = RmsNorm, self-attention (QK RmsNorm, qkv bias), RmsNorm, cross-attention (QK
RmsNorm), RmsNorm, FFN (2048, tanh-GELU); image history 2, 3 cameras, action chunk 64, state
dim 128, 5 inference steps. [M]: SigLIP so400m-patch14-384 (27 layers, d 1152, 16 heads of
72, MLP 4304, 729 tokens an image); cross-attention alternates text / image every other layer;
the x sequence is [timestep, control freq, state, 64 actions] = 67 tokens; 64 real T5
tokens; 3 new images a step (history features cached); K / V of the 4374 image tokens
recomputed once an inference; T5-XXL on the host once per instruction.

Route: gemm_tm everywhere (more than 4096 tokens split in calls), K / V channel-major,
attention on the head-dim pair (tm at head dim 64 where cheaper), QK-norm as rmsnorm_rows
on [tokens x 32, 64] rows.
"""

from __future__ import annotations

from pai_mapping.core import Att, Model, gated_residual_cycles, load

ID = "rdt1b"
TITLE = "RDT-1B (3 cameras x 2 frames, 5 diffusion steps)"
DOCS_M = 15590
PORTED_M = 15592
DOCS_NOTE = "docs rounds to 15.59 G; the package gives 15,592.5 M, the old script's figure exactly"

D, NH, HD, FF, NL = 2048, 32, 64, 2048, 28
NIMG, NTOK_I, NHIST, STEPS = 3, 729, 2, 5
LI, LT, TQ = NIMG * NHIST * NTOK_I, 64, 67
S1, S2 = "SigLIP so400m x3 new images", "Adaptors + cross K/V (once/inference)"
S3, S4 = "DiT step x5 (67 tokens)", "Step glue"
_BR = dict(has_bias=True, has_residual=True)


def _siglip(m: Model) -> None:
    sd, sh, shd, sff, sn, sl = 1152, 16, 72, 4304, NTOK_I, 27
    n = sl * NIMG
    m.at(S1)
    patchify = load("linear/patchify_tm/test_patchify_tm.py").expected_cycles
    cyc = patchify(dict(patch=14, channels=3, height=378, width=378))
    m.add("patchify 14x14x3 (384 px) on chip", "patchify_tm", NIMG, cyc)
    m.gemm("patch embed 588->1152 +b +pos", (sn, 588, sd), NIMG, **_BR)
    m.ln("LN x2 / layer", 2 * n, sn, sd)
    m.gemm("layer q (x27 layers x3 img)", (sn, sd, sd), n, has_bias=True)
    for nm in ("k K^T", "v V^T"):
        m.gemm(f"layer {nm} (x27 layers x3 img)", (sn, sd, sd), n, has_bias=True, cm_out=True)
    m.attn(f"{sh}x{shd} {sn}x{sn} (x27x3)", Att(sh, shd, sn, sn), n)
    m.gemm("out_proj +res", (sn, sd, sd), n, **_BR)
    m.gemm("fc1 gelu", (sn, sd, sff), n, has_bias=True, act_out=4)
    m.gemm("fc2 +res", (sn, sff, sd), n, **_BR)
    m.ln("post LN", NIMG, sn, sd)


def _adaptors(m: Model) -> None:
    m.at(S2)
    m.gemm("img adaptor 1152->2048 gelu", (LI, 1152, D), has_bias=True, act_out=4)
    m.gemm("img adaptor 2048->2048 (+cond pos)", (LI, D, D), **_BR)
    m.gemm(f"lang adaptor 4096->2048 gelu ({LT} tok)", (LT, 4096, D), has_bias=True, act_out=4)
    m.gemm("lang adaptor 2048->2048", (LT, D, D), has_bias=True)
    for c in "KV":
        m.gemm(f"cross {c}^T, image layers over {LI} tokens", (LI, D, D), 14,
               has_bias=True, cm_out=True)  # fmt: skip
    m.rms("cross k-norm (rows [tok*32, 64])", 14, LI * NH, HD)
    for c in "KV":
        m.gemm(f"cross {c}^T, text layers", (LT, D, D), 14, has_bias=True, cm_out=True)
    m.rms("cross k-norm text", 14, LT * NH, HD)


def _dit(m: Model) -> None:
    n = NL * STEPS
    m.at(S3)
    m.gemm(
        "state/action adaptor 256->2048 (65 tok, mlp3x)",
        (65, 256, D),
        STEPS,
        has_bias=True,
        act_out=4,
    )
    m.gemm("state/action adaptor 2048->2048 (2)", (65, D, D), STEPS, has_bias=True, act_out=4)
    m.gemm("state/action adaptor 2048->2048 (3)", (65, D, D), STEPS, has_bias=True)
    m.gemm(
        "timestep + freq embed MLP 256->2048 (2 x 1 tok)",
        (1, 256, D),
        2 * STEPS,
        has_bias=True,
        act_out=4,
    )
    m.gemm("timestep + freq embed MLP 2048->2048", (1, D, D), 2 * STEPS, has_bias=True)
    m.rms("RmsNorm x3 / layer", 3 * n, TQ, D)
    m.gemm("self q", (TQ, D, D), n, has_bias=True)
    for nm in ("k K^T", "v V^T"):
        m.gemm(f"self {nm}", (TQ, D, D), n, has_bias=True, cm_out=True)
    m.rms("self qk-norm (rows [67*32, 64]) x2", 2 * n, TQ * NH, HD)
    m.attn(f"self {NH}x{HD} {TQ}x{TQ}", Att(NH, HD, TQ, TQ), n)
    m.gemm("self out_proj +res", (TQ, D, D), n, **_BR)
    m.gemm("cross q", (TQ, D, D), n, has_bias=True)
    m.rms("cross q-norm", n, TQ * NH, HD)
    m.attn(f"cross-image {NH}x{HD} {TQ}x{LI}", Att(NH, HD, TQ, LI), 14 * STEPS)
    m.attn(f"cross-text {NH}x{HD} {TQ}x{LT}", Att(NH, HD, TQ, LT), 14 * STEPS)
    m.gemm("cross out_proj +res", (TQ, D, D), n, **_BR)
    m.gemm("FFN fc1 2048->2048 gelu", (TQ, D, FF), n, has_bias=True, act_out=4)
    m.gemm("FFN fc2 +res", (TQ, FF, D), n, **_BR)
    m.rms("final RmsNorm", STEPS, 64, D)
    m.gemm("final MLP 2048->2048 gelu", (64, D, D), STEPS, has_bias=True, act_out=4)
    m.gemm("final MLP 2048->128", (64, D, 128), STEPS, has_bias=True)
    m.at(S4)
    m.add("scheduler step (x_{t-1} = a x + b eps) scale + residual [E]",
          "scale + gated_residual_rows", STEPS, gated_residual_cycles(64, 128), 0, " [E]")  # fmt: skip


def build() -> Model:
    m = Model(TITLE)
    _siglip(m)
    _adaptors(m)
    _dit(m)
    return m
