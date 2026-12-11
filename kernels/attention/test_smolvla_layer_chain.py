"""A whole SmolVLA-style transformer layer on one Chain, every step on the
emulator, against torch in float64 (the layer totals of the SmolVLA mapping
guide rest on each step's formula; this test runs the steps back to back).

Reduced shapes, the real structure (head_dim 64, FP32):

``test_siglip_layer``: LayerNorm -> q / k / v gemm_tm (bias; k and v with
``cm_out``) -> attn_scores_tm -> attn_softmax_tm -> attn_v_tm -> out_proj
(bias, the layer input as the accumulator seed) -> LayerNorm -> fc1
(``gelu_tanh``) -> fc2 (bias, the stream as the seed). 3 heads (a head pair
and a lone head), width 192, 24 tokens, MLP 256.

``test_vlm_layer``: rmsnorm_rows (``weight = false``, the weight folded into
the next GEMMs) -> q / k / v gemm_tm -> RoPE (rope_tm on q, rope on the
channel-major K) -> grouped-query attention (3 query heads over 1 KV head,
padded-key mask) -> o_proj (+ residual) -> rmsnorm_rows -> gate|up gemm_tm
-> ``gated`` down_proj (silu(g) * u, + residual).

Each step's cycles are held to its kernel's own ``expected_cycles``; a step's
output stays in XMEM as the next step's input (no host copy but the weights,
the masks and the cos / sin tables).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
KERNELS = HERE.parent
D = 64
EXP2_SCALE = float(np.float32(0.125 * math.log2(math.e)))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(f"{name}_layer_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load(HERE / "attn_scores_tm" / "gen.py", "attn_gen")
ROPE = _load(KERNELS / "elementwise" / "rope" / "gen.py", "rope_gen")
ROPE_TM = _load(KERNELS / "elementwise" / "rope_tm" / "gen.py", "rope_tm_gen")
CYC_GEMM = _load(KERNELS / "linear" / "gemm_tm" / "test_gemm_tm.py", "gemm_test").expected_cycles
CYC_LN = _load(
    KERNELS / "normalize" / "layernorm_rows" / "test_layernorm_rows.py", "ln_test"
).expected_cycles
CYC_RMS = _load(
    KERNELS / "normalize" / "rmsnorm_rows" / "test_rmsnorm_rows.py", "rms_test"
).expected_cycles
CYC_S = _load(HERE / "attn_scores_tm" / "test_attn_scores_tm.py", "s_test").expected_cycles
CYC_P = _load(HERE / "attn_softmax_tm" / "test_attn_softmax_tm.py", "p_test").expected_cycles
CYC_V = _load(HERE / "attn_v_tm" / "test_attn_v_tm.py", "v_test").expected_cycles
EAGER = _load(HERE / "test_attn_tm_chain.py", "tm_chain").eager_attention


def gemm_params(tokens, inp, out, **kw):
    base = dict(
        tokens=tokens, in_features=inp, out_features=out, has_bias=False,
        has_residual=False, act_out=0, gated=False, gate_act=0, cm_out=False,
        cache_keys=0, key_offset=0, cache_write=False, agg_last=-1,
    )  # fmt: skip
    return {**base, **kw}


class Layer:
    """One Chain; ``step`` runs a kernel, holds its outputs and pins its cycles."""

    def __init__(self):
        self.chain = Chain(FP32)
        self.cycles = {}

    def step(self, label, formula, manifest, params, inputs, **kw):
        s = self.chain.run(manifest, params, inputs, check=True, **kw)
        assert s.result.passed, f"{label}: {s.result.describe()}"
        assert s.result.cycles == formula, (label, s.result.cycles, formula)
        for res in s.resident.values():
            self.chain.hold(res)
        self.cycles[label] = s.result.cycles
        return s

    def out(self, step, name):
        return np.asarray(step.result.outputs[name], np.float64)


def f32(rng, *shape, lim):
    return rng.uniform(-lim, lim, shape).astype(np.float32)


def test_siglip_layer():  # noqa: PLR0915 one linear scenario
    tokens, width, heads, mlp = 24, 192, 3, 256
    rng = np.random.default_rng(768)
    lim = 1 / math.sqrt(width)
    x = rng.normal(0, 1, (tokens, width)).astype(np.float32)
    w = {n: f32(rng, width, width, lim=lim) for n in ("q", "k", "v", "o")}
    b = {n: f32(rng, width, lim=0.2) for n in ("q", "k", "v", "o")}
    w1, b1 = f32(rng, mlp, width, lim=lim), f32(rng, mlp, lim=0.2)
    w2, b2 = f32(rng, width, mlp, lim=1 / math.sqrt(mlp)), f32(rng, width, lim=0.2)
    g1, be1 = rng.uniform(0.5, 1.5, width).astype(np.float32), f32(rng, width, lim=0.3)
    g2, be2 = rng.uniform(0.5, 1.5, width).astype(np.float32), f32(rng, width, lim=0.3)
    eps = 1e-6

    L = Layer()
    gemm = load_manifest(KERNELS / "linear" / "gemm_tm")
    ln = load_manifest(KERNELS / "normalize" / "layernorm_rows")
    lnp = {"batch": tokens, "features": width, "eps": eps, "act": 0}

    n1 = L.step("layernorm 1", CYC_LN(tokens, width), ln, lnp, {"x": x, "gamma": g1, "beta": be1})
    proj = {}
    for name in ("q", "k", "v"):
        cm = name != "q"
        p = gemm_params(tokens, width, width, has_bias=True, cm_out=cm)
        proj[name] = L.step(
            f"{name}_proj",
            CYC_GEMM(p),
            gemm,
            p,
            {"x": n1.resident["y"], "w": w[name], "b": b[name]},
        )
    dims = {"heads": heads, "kv_heads": heads, "lq": tokens, "lk": tokens}
    sc = L.step(
        "scores", CYC_S(heads, heads, tokens, tokens, False), load_manifest(HERE / "attn_scores_tm"),
        {**dims, "masked": False}, {"q": proj["q"].resident["y"], "k": proj["k"].resident["yc"]},
    )  # fmt: skip
    so = L.step(
        "softmax", CYC_P(heads, tokens, tokens), load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": tokens, "lk": tokens, "exp2_scale": EXP2_SCALE},
        {"s": sc.resident["s"]},
    )  # fmt: skip
    pv = L.step(
        "p.v", CYC_V(heads, heads, tokens, tokens), load_manifest(HERE / "attn_v_tm"), dims,
        {"e": so.resident["e"], "rv": so.resident["rv"], "v": proj["v"].resident["yc"]},
    )  # fmt: skip
    po = gemm_params(tokens, width, width, has_bias=True, has_residual=True)
    out = L.step(
        "out_proj", CYC_GEMM(po), gemm, po,
        {"x": pv.resident["o"], "w": w["o"], "b": b["o"], "r": x},
    )  # fmt: skip
    n2 = L.step(
        "layernorm 2", CYC_LN(tokens, width), ln, lnp,
        {"x": out.resident["y"], "gamma": g2, "beta": be2},
    )  # fmt: skip
    p1 = gemm_params(tokens, width, mlp, has_bias=True, act_out=2)
    fc1 = L.step("fc1", CYC_GEMM(p1), gemm, p1, {"x": n2.resident["y"], "w": w1, "b": b1})
    p2 = gemm_params(tokens, mlp, width, has_bias=True, has_residual=True)
    fc2 = L.step(
        "fc2", CYC_GEMM(p2), gemm, p2,
        {"x": fc1.resident["y"], "w": w2, "b": b2, "r": out.resident["y"]},
    )  # fmt: skip

    # torch, float64
    t = lambda a: torch.from_numpy(np.asarray(a)).double()  # noqa: E731
    F = torch.nn.functional
    h = F.layer_norm(t(x), (width,), t(g1), t(be1), eps)
    q, k, v = (h @ t(w[n]).T + t(b[n]) for n in ("q", "k", "v"))
    o = EAGER(q.numpy(), k.numpy(), v.numpy(), None, heads, heads)
    stream = t(x) + t(o) @ t(w["o"]).T + t(b["o"])
    h2 = F.layer_norm(stream, (width,), t(g2), t(be2), eps)
    want = stream + F.gelu(h2 @ t(w1).T + t(b1), approximate="tanh") @ t(w2).T + t(b2)

    got = L.out(fc2, "y")
    np.testing.assert_allclose(got, want.numpy(), rtol=2e-4, atol=5e-5)
    # not degenerate: each half of the layer moves the stream
    assert np.abs(got - stream.numpy()).max() > 0.05
    assert np.abs(stream.numpy() - x).max() > 0.05
    err = np.abs(got - want.numpy()).max()
    print(f"siglip layer cycles {L.cycles}, total {sum(L.cycles.values())}, max err {err:.2e}")


def test_vlm_layer():  # noqa: PLR0915 one linear scenario
    tokens, valid, width, heads, kv, inter = 20, 17, 192, 3, 1, 128
    eps = 1e-6
    rng = np.random.default_rng(960)
    lim = 1 / math.sqrt(width)
    x = rng.normal(0, 1, (tokens, width)).astype(np.float32)
    wq, wo = f32(rng, heads * D, width, lim=lim), f32(rng, width, heads * D, lim=lim)
    wk, wv = f32(rng, kv * D, width, lim=lim), f32(rng, kv * D, width, lim=lim)
    wg, wu = f32(rng, inter, width, lim=lim), f32(rng, inter, width, lim=lim)
    wd = f32(rng, width, inter, lim=1 / math.sqrt(inter))
    n1w, n2w = (rng.uniform(0.5, 1.5, width).astype(np.float32) for _ in range(2))
    keep = np.zeros((tokens, tokens), bool)  # padded keys are masked, every query sees the rest
    keep[:, :valid] = True
    # the RMSNorm weight folded into the next GEMMs' columns
    fold = lambda w, nw: (w.astype(np.float64) * nw[None, :]).astype(np.float32)  # noqa: E731
    wq_f, wk_f, wv_f = fold(wq, n1w), fold(wk, n1w), fold(wv, n1w)
    wg_f, wu_f = fold(wg, n2w), fold(wu, n2w)
    # gate|up interleaved: one output tile of g, then one of u, per 128-feature block
    gu_w = np.concatenate([wg_f, wu_f]).reshape(2, inter // 128, 128, width)
    gu_w = gu_w.transpose(1, 0, 2, 3).reshape(2 * inter, width)

    L = Layer()
    gemm = load_manifest(KERNELS / "linear" / "gemm_tm")
    rms = load_manifest(KERNELS / "normalize" / "rmsnorm_rows")
    rp = {
        "tokens": tokens,
        "features": width,
        "eps": eps,
        "weight": False,
        "modulate": False,
        "act": 0,
    }
    n1 = L.step("rmsnorm 1", CYC_RMS(tokens, width, False), rms, rp, {"x": x})
    pq = gemm_params(tokens, width, heads * D)
    pk = gemm_params(tokens, width, kv * D, cm_out=True)
    q = L.step("q_proj", CYC_GEMM(pq), gemm, pq, {"x": n1.resident["y"], "w": wq_f})
    k = L.step("k_proj", CYC_GEMM(pk), gemm, pk, {"x": n1.resident["y"], "w": wk_f})
    v = L.step("v_proj", CYC_GEMM(pk), gemm, pk, {"x": n1.resident["y"], "w": wv_f})

    pos = np.arange(tokens)
    cos, sin = ROPE.rope_tables(D, pos)
    kr = L.step(
        "rope k", 4 * kv * (D // 2) * (-(-tokens // 128)) + 5, load_manifest(KERNELS / "elementwise" / "rope"),
        {"heads": kv, "head_dim": D, "tokens": tokens},
        {"x": k.resident["yc"], "cos": cos.astype(np.float32), "sin": sin.astype(np.float32)},
    )  # fmt: skip
    qcos, qsin = ROPE_TM.rope_tables(D, pos)
    qr = L.step(
        "rope q", 3 * (-(-heads * D // 128)) * tokens + 4, load_manifest(KERNELS / "elementwise" / "rope_tm"),
        {"tokens": tokens, "width": heads * D, "features": heads * D, "head_dim": D},
        {"x": q.resident["y"], "cos": qcos.astype(np.float32), "sin": qsin.astype(np.float32)},
    )  # fmt: skip

    dims = {"heads": heads, "kv_heads": kv, "lq": tokens, "lk": tokens}
    sc = L.step(
        "scores", CYC_S(heads, kv, tokens, tokens, True), load_manifest(HERE / "attn_scores_tm"),
        {**dims, "masked": True},
        {"q": qr.resident["y"], "k": kr.resident["y"], "m": GEN.mask_bias(keep).astype(np.float32)},
    )  # fmt: skip
    so = L.step(
        "softmax", CYC_P(heads, tokens, tokens), load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": tokens, "lk": tokens, "exp2_scale": EXP2_SCALE},
        {"s": sc.resident["s"]},
    )  # fmt: skip
    pv = L.step(
        "p.v", CYC_V(heads, kv, tokens, tokens), load_manifest(HERE / "attn_v_tm"), dims,
        {"e": so.resident["e"], "rv": so.resident["rv"], "v": v.resident["yc"]},
    )  # fmt: skip
    po = gemm_params(tokens, heads * D, width, has_residual=True)
    out = L.step("o_proj", CYC_GEMM(po), gemm, po, {"x": pv.resident["o"], "w": wo, "r": x})
    n2 = L.step("rmsnorm 2", CYC_RMS(tokens, width, False), rms, rp, {"x": out.resident["y"]})
    pgu = gemm_params(tokens, width, 2 * inter)
    gu = L.step("gate|up", CYC_GEMM(pgu), gemm, pgu, {"x": n2.resident["y"], "w": gu_w})
    pd = gemm_params(tokens, inter, width, has_residual=True, gated=True)
    down = L.step(
        "down (gated)", CYC_GEMM(pd), gemm, pd,
        {"gu": gu.resident["y"], "w": wd, "r": out.resident["y"]},
    )  # fmt: skip

    # torch, float64
    t = lambda a: torch.from_numpy(np.asarray(a)).double()  # noqa: E731
    F = torch.nn.functional
    rmsn = lambda a: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + eps)  # noqa: E731
    h = rmsn(t(x))
    qh = (h @ t(wq_f).T).reshape(tokens, heads, D)
    kh = (h @ t(wk_f).T).reshape(tokens, kv, D)
    vh = h @ t(wv_f).T

    def rope(a):
        c = np.concatenate(
            [np.cos(pos[:, None] / (1e4 ** ((2.0 / D) * np.arange(D // 2))))] * 2, -1
        )
        s = np.concatenate(
            [np.sin(pos[:, None] / (1e4 ** ((2.0 / D) * np.arange(D // 2))))] * 2, -1
        )
        a = a.numpy()
        rot = np.concatenate([-a[..., D // 2 :], a[..., : D // 2]], -1)
        return a * c[:, None] + rot * s[:, None]

    o = EAGER(
        rope(qh).reshape(tokens, -1).astype(np.float32),
        rope(kh).reshape(tokens, -1).astype(np.float32),
        vh.numpy().astype(np.float32),
        keep, heads, kv,
    )  # fmt: skip
    stream = t(x) + t(o) @ t(wo).T
    h2 = rmsn(stream)
    want = stream + (F.silu(h2 @ t(wg_f).T) * (h2 @ t(wu_f).T)) @ t(wd).T

    got = L.out(down, "y")
    np.testing.assert_allclose(got, want.numpy(), rtol=2e-4, atol=5e-5)
    assert np.abs(got - stream.numpy()).max() > 0.05
    assert np.abs(stream.numpy() - x).max() > 0.05
    err = np.abs(got - want.numpy()).max()
    print(f"vlm layer cycles {L.cycles}, total {sum(L.cycles.values())}, max err {err:.2e}")
