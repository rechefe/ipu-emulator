"""V-JEPA 2-AC (facebookresearch/vjepa2), one planned action by CEM, FP32, 1 GHz.

From ``src/models`` (``vit_giant_xformers``, ``vit_ac_predictor``) and arXiv 2506.09985, except [M]: the
256 x 256 input and the top-10 elites. Encoder ViT-g/16 (40 layers, d 1408, 22 heads of 64, MLP 6144 GELU,
3-D RoPE), 256 x 256 input, tubelet 2 (a still frame is repeated, so the temporal kernel
folds offline into a 768 -> 1408 patch GEMM), 256 tokens a frame; action-conditioned
predictor 24 layers, d 1024, 16 heads of 64, MLP 4096, input proj 1408 -> 1024, output proj
1024 -> 1408, 258 tokens a timestep (256 patches + action + state), block-causal over
timesteps; goal = the encoded goal image (once a task). Planning: CEM, 800 samples x 10
iterations, top-10 elites, horizon 1 action from a 1-frame context (variant ``ctx2``: a
2-frame context); the paper's GPU figure is about 16 s an action. Samples batch 15 a gemm_tm
call (3870 tokens, under the 4096 cap), attention per sample.

[E] The L1 energy |pred - goal| as two relu passes and a sum; the elite sort, the Gaussian
sampling and the mean / std update are on the host (no RNG, no sort).
"""

from __future__ import annotations

from pai_mapping.core import Att, Model, cdiv, gated_residual_cycles, load, rope_tm_cycles

ID = "vjepa2_ac"
TITLE = "V-JEPA 2-AC (one planned action: CEM 800 samples x 10 iterations)"
VARIANTS = {"ctx2": "2-frame context (516 tokens, block-causal)"}

B15, NSAMP, ITERS = 15, 800, 10
_BR = dict(has_bias=True, has_residual=True)


def _encoder(m: Model) -> None:
    t, d, nh, ff, nl = 256, 1408, 22, 6144, 40
    m.at("Encoder ViT-g (1 frame / action)")
    patchify = load("linear/patchify_tm/test_patchify_tm.py").expected_cycles
    cyc = patchify(dict(patch=16, channels=3, height=256, width=256))
    m.add("patchify 16x16x3 on chip", "patchify_tm", 1, cyc)
    m.gemm("patch embed 768->1408 (tubelet folded)", (t, 768, d), has_bias=True)
    m.ln("LN x2 / layer + final", 2 * nl + 1, t, d)
    m.gemm("q (x40)", (t, d, d), nl, has_bias=True)
    for nm in ("k K^T", "v V^T"):
        m.gemm(f"{nm} (x40)", (t, d, d), nl, has_bias=True, cm_out=True)
    m.add("3D RoPE q,k (host tables)", "rope_tm", 2 * nl, rope_tm_cycles(t, d, 64))
    m.attn(f"{nh}x64 {t}x{t}", Att(nh, 64, t, t), nl)
    m.gemm("out_proj +res", (t, d, d), nl, **_BR)
    m.gemm("fc1 gelu 1408->6144", (t, d, ff), nl, has_bias=True, act_out=4)
    m.gemm("fc2 +res 6144->1408", (t, ff, d), nl, **_BR)


def _predictor(m: Model, nctx: int) -> None:
    d, nt = 1408, 258 * nctx
    nb, n_roll = cdiv(NSAMP, B15) * ITERS, NSAMP * ITERS
    pd, ph, pf, pl = 1024, 16, 4096, 24
    tb = B15 * nt
    m.at("Predictor 24L x 8000 rollouts")
    m.gemm("in proj 1408->1024 (batched)", (B15 * 256 * nctx, d, pd), nb, has_bias=True)
    m.gemm("action/state embed 8->1024 (batched)", (B15 * 2 * nctx, 8, pd), nb, has_bias=True)
    m.ln("LN x2 / layer + final (batched)", nb * (2 * pl + 1), tb, pd)
    m.gemm("q (x24, batched)", (tb, pd, pd), pl * nb, has_bias=True)
    for nm in ("k K^T", "v V^T"):
        m.gemm(f"{nm} (x24, batched)", (tb, pd, pd), pl * nb, has_bias=True, cm_out=True)
    m.add("3D RoPE q,k (batched)", "rope_tm", 2 * pl * nb, rope_tm_cycles(tb, pd, 64))
    tag = " block-causal" if nctx > 1 else ""
    m.attn(f"{ph}x64 {nt}x{nt}{tag}", Att(ph, 64, nt, nt, masked=nctx > 1), pl * n_roll)
    m.gemm("out_proj +res (batched)", (tb, pd, pd), pl * nb, **_BR)
    m.gemm("fc1 gelu 1024->4096 (batched)", (tb, pd, pf), pl * nb, has_bias=True, act_out=4)
    m.gemm("fc2 +res 4096->1024 (batched)", (tb, pf, pd), pl * nb, **_BR)
    m.gemm("out proj 1024->1408 (batched, last-step tokens only)", (B15 * 256, pd, d), nb,
           has_bias=True)  # fmt: skip
    m.at("Energy + CEM")
    cyc = 3 * gated_residual_cycles(256, d) + 256 * cdiv(d, 128)
    m.add("L1 energy |pred-goal|: 3 elementwise passes + row sums [E]",
          "gated_residual_rows relu", n_roll, cyc, 0, " [E]")  # fmt: skip
    m.add("top-10 elites sort, mean/std update, Gaussian sampling: HOST (ISA-blocked)",
          "HOST", ITERS, 0)  # fmt: skip


def _build(nctx: int) -> Model:
    m = Model(TITLE if nctx == 1 else "V-JEPA 2-AC, 2-frame context")
    _encoder(m)
    _predictor(m, nctx)
    return m


def build() -> Model:
    return _build(1)


def ctx2() -> Model:
    return _build(2)
