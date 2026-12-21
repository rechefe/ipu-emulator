"""General-head_dim token-major attention on one Chain, for the Physical-AI
models beyond SmolVLA: attn_scores_hd -> attn_softmax_tm -> attn_v_hd,
against torch eager attention in float64.

Q token-major ``[tokens, heads * D]`` (heads at stride D, as gemm_tm emits),
K / V channel-major ``[kv_heads * D, keys]`` (gemm_tm cm_out; the host
transposes here), O token-major. S and the softmax's e / rv are handed over
in XMEM. The reference is HF-style eager attention: K / V
``repeat_interleave``d per query head, ``q k^T * scale``, the optional
Gemma-2 softcap ``cap * tanh(w / cap)``, ``masked_fill`` with
``finfo(float32).min``, softmax, ``P @ V``. The softcap rides the kernels'
contract: attn_scores_hd stores ``tanh(q k * scale / cap) + m * scale / cap``
(softcap_inv = scale / cap) and attn_softmax_tm's exp2_scale = cap * log2(e).

The calls (reduced head / token counts where noted): SigLIP so400m (72-wide
heads straddling row tiles, no mask), Gemma MQA (8 / 1 x 256, pi0's
prefix-LM mask), Llama-2 decode (128-wide heads, lq = 1, causal over 300
keys), Gemma-2 with softcap 50 (8 / 4 x 256, causal), GR00T's DiT (32 x 48,
49 tokens, full size), RDT's image cross-attention (67 queries over a long
key-padded context). The table test evaluates the pinned formulas at the
real model shapes.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent
LOG2E = math.log2(math.e)


def _load(kernel, name):
    path = HERE / kernel / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{kernel}_{name}_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load("attn_scores_hd", "gen")
CYC_S = _load("attn_scores_hd", "test_attn_scores_hd").expected_cycles
CYC_P = _load("attn_softmax_tm", "test_attn_softmax_tm").expected_cycles
CYC_V = _load("attn_v_hd", "test_attn_v_hd").expected_cycles
CYC_S64 = _load("attn_scores_tm", "test_attn_scores_tm").expected_cycles
CYC_V64 = _load("attn_v_tm", "test_attn_v_tm").expected_cycles

#: name: (heads, kv_heads, head_dim, lq, lk, mask kind or None, softcap or 0)
CALLS = {
    "siglip_so400m": (4, 4, 72, 256, 256, None, 0),  # 16 heads in the model
    "gemma_mqa_prefix": (8, 1, 256, 24, 24, "prefix_lm", 0),
    "llama2_decode": (4, 4, 128, 1, 300, "causal", 0),  # 32 heads in the model
    "gemma2_softcap": (8, 4, 256, 20, 20, "causal", 50.0),
    "gr00t_dit": (32, 32, 48, 49, 49, None, 0),
    "rdt_cross": (2, 2, 64, 67, 1000, "cross", 0),  # 32 heads, 4374 keys in the model
}


def f32(x):
    return float(np.float32(x))


def eager_attention(q, k, v, keep, heads, kv, d, softcap):  # noqa: PLR0913 -- the call's shape
    group = heads // kv
    lq, lk = q.shape[0], k.shape[0]
    qh = torch.from_numpy(q).double().reshape(lq, heads, d).transpose(0, 1)
    kh = torch.from_numpy(k).double().reshape(lk, kv, d).transpose(0, 1).repeat_interleave(group, 0)
    vh = torch.from_numpy(v).double().reshape(lk, kv, d).transpose(0, 1).repeat_interleave(group, 0)
    w = qh @ kh.transpose(1, 2) * d**-0.5
    if softcap:
        w = softcap * torch.tanh(w / softcap)
    if keep is not None:
        w = w.masked_fill(~torch.from_numpy(keep)[None], torch.finfo(torch.float32).min)
    o = torch.softmax(w, dim=-1) @ vh
    return o.transpose(0, 1).reshape(lq, heads * d).numpy()


def run_chain(q, k, v, keep, dims, softcap):
    heads, d = dims["heads"], dims["head_dim"]
    lq, lk = q.shape[0], k.shape[0]
    tq = -(-heads * d // 128)
    masked = keep is not None
    scale = d**-0.5
    sci = f32(scale / softcap) if softcap else 0.0
    exp2_scale = f32(softcap * LOG2E) if softcap else f32(scale * LOG2E)
    chain = Chain(FP32)
    ins = {"q": GEN.q_rows(q, tq), "k": GEN.to_cm(k)}
    if masked:
        ins["m"] = GEN.mask_bias(keep).astype(np.float32)
    sp = {**dims, "lq": lq, "lk": lk, "masked": masked, "softcap_inv": sci}
    scores = chain.run(load_manifest(HERE / "attn_scores_hd"), sp, ins, check=True)
    assert scores.result.passed, scores.result.describe()
    soft = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": lq, "lk": lk, "exp2_scale": exp2_scale},
        {"s": scores.resident["s"]},
        check=True,
    )
    assert soft.result.passed, soft.result.describe()
    out = chain.run(
        load_manifest(HERE / "attn_v_hd"),
        {**dims, "lq": lq, "lk": lk},
        {"e": soft.resident["e"], "rv": soft.resident["rv"], "v": GEN.to_cm(v)},
        check=True,
    )
    assert out.result.passed, out.result.describe()
    cycles = (scores.result.cycles, soft.result.cycles, out.result.cycles)
    return np.asarray(out.result.outputs["o"], np.float64), cycles


@pytest.mark.parametrize("name", CALLS)
def test_the_chain_matches_eager_attention(name):
    heads, kv, d, lq, lk, kind, softcap = CALLS[name]
    rng = np.random.default_rng(lq * 1000 + lk + d)
    keep = GEN.allowed(kind, lq, lk, rng) if kind else None
    q = rng.normal(0, 1, (lq, heads * d)).astype(np.float32)
    k = rng.normal(0, 1, (lk, kv * d)).astype(np.float32)
    v = rng.uniform(-1, 1, (lk, kv * d)).astype(np.float32)
    if softcap:  # logits large enough for the cap to matter
        q *= 6.0
    dims = {"heads": heads, "kv_heads": kv, "head_dim": d}

    o, cycles = run_chain(q, k, v, keep, dims, softcap)

    want = eager_attention(q, k, v, keep, heads, kv, d, softcap)
    np.testing.assert_allclose(o, want, rtol=2e-4, atol=3e-5)
    assert cycles == (
        CYC_S(heads, kv, d, lq, lk, keep is not None, bool(softcap)),
        CYC_P(heads, lq, lk),
        CYC_V(heads, kv, d, lq, lk),
    )
    assert np.abs(o).max() > 0.05 and o.std() > 0.01, "output is (near) zero / constant"
    if softcap:
        plain = eager_attention(q, k, v, keep, heads, kv, d, 0.0)
        assert np.abs(plain - want).max() > 1e-2, "the softcap does not change the output"
    if keep is not None and keep.shape[0] > 1:
        free = eager_attention(q, k, v, None, heads, kv, d, softcap)
        assert np.abs(free - want).max() > 1e-2, "the mask does not change the output"
    macs = 2 * heads * lq * lk * d
    print(f"{name}: cycles {cycles} = {sum(cycles)}, utilization {macs / (128 * sum(cycles)):.1%}")


#: Real model shapes: (heads, kv, head_dim, lq, lk, masked, softcap, calls a step / note)
MODELS = {
    "SigLIP so400m 224px (pi0, OpenVLA, ...)": (16, 16, 72, 256, 256, False, False),
    "SigLIP so400m 27x27 (RDT image enc.)": (16, 16, 72, 729, 729, False, False),
    "DINOv2-L (OpenVLA)": (16, 16, 64, 261, 261, False, False),
    "Llama-2 7B prefill (OpenVLA)": (32, 32, 128, 280, 280, True, False),
    "Llama-2 7B decode": (32, 32, 128, 1, 300, True, False),
    "Gemma 2B prefix (pi0)": (8, 1, 256, 816, 816, True, False),
    "Gemma 300M suffix (pi0)": (8, 1, 256, 51, 867, True, False),
    "Gemma 2B decode (pi0-FAST)": (8, 1, 256, 1, 1018, True, False),
    "Gemma-2 2B (SpatialVLA, softcap)": (8, 4, 256, 300, 300, True, True),
    "Qwen2.5-0.5B prefill (MiniVLA)": (14, 2, 64, 300, 300, True, False),
    "Qwen3-1.7B prefill (GR00T)": (16, 8, 128, 300, 300, True, False),
    "GR00T DiT self": (32, 32, 48, 49, 49, False, False),
    "RDT self": (32, 32, 64, 67, 67, False, False),
    "RDT image cross": (32, 32, 64, 67, 4374, True, False),
    "CogACT DiT-S": (4, 4, 96, 17, 17, False, False),
    "Octo-base": (12, 12, 64, 660, 660, True, False),
    # Learned-query pooling: lq learned queries cross-attend to the tokens (no new kernel).
    "SigLIP so400m MAP head, 1 probe": (16, 16, 72, 1, 729, False, False),
    "HPT stem pooling, 16 latents": (8, 8, 64, 16, 49, False, False),
    "ACT decoder cross, 100 queries": (8, 8, 64, 100, 302, False, False),
}


def table():
    rows = []
    for name, (heads, kv, d, lq, lk, masked, softcap) in MODELS.items():
        s = CYC_S(heads, kv, d, lq, lk, masked, softcap)
        p = CYC_P(heads, lq, lk)
        v = CYC_V(heads, kv, d, lq, lk)
        tot = s + p + v
        sol = 2 * heads * lq * lk * d / 128
        tm = None
        if d == 64 and not softcap:
            tm = CYC_S64(heads, kv, lq, lk, masked) + p + CYC_V64(heads, kv, lq, lk)
        rows.append((name, s, p, v, tot, sol / tot, None if tm is None else sol / tm))
    return rows


def test_model_table():
    print("| call | scores | softmax | P.V | cycles | util (hd) | util (_tm, D 64) |")
    for name, s, p, v, tot, u, utm in table():
        tm = f"{utm:.1%}" if utm is not None else "-"
        print(f"| {name} | {s} | {p} | {v} | {tot} | {u:.1%} | {tm} |")
    # Keys ride the lanes: the bound is lane occupancy lk / (128 ceil(lk / 128)).
    # Every call reaches >= 85% of it (decode, lq = 1, pays a phantom query in the softmax).
    for name, *_, u, _utm in table():
        heads, kv, d, lq, lk, *_ = MODELS[name]
        occupancy = lk / (128 * -(-lk // 128))
        assert u > 0.85 * occupancy, (name, u, occupancy)
