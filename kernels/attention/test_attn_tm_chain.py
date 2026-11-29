"""Token-major SmolVLA / SigLIP attention on one Chain: attn_scores_tm ->
attn_softmax_tm -> attn_v_tm, against torch eager attention in float64.

Q arrives token-major ``[tokens, heads * 64]`` (as gemm_tm emits it), K and V
channel-major ``[kv_heads * 64, keys]`` (gemm_tm's cm_out output; here the
host transposes the token-major K / V), O leaves token-major ``[tokens, heads
* 64]`` for o_proj. The steps hand S and P over in XMEM (``Resident``); each
step is held to its own golden too. The reference is SmolVLA's
``eager_attention_forward``: K / V ``repeat_interleave``d per query head,
``masked_fill`` with ``finfo(float32).min``, softmax of ``scale * q k^T``,
``P @ V``. The calls: the VLM prefix (241 x 241, padded language + a state
token), the action expert's self-attention (50 queries over 241 prefix + 50
causal action keys) and cross-attention (50 over 241), all at the real
lengths with fewer heads (groups of 3 and 2, pairs crossing a KV group, a
lone last head), and SigLIP-style plain MHA without a mask at 256 tokens.

The cycle test pins each step to its kernel's formula (the kernels' own
tests pin the formulas) and the table test evaluates them at the four full
SmolVLA shapes: cycles, speed of light = MACs / 128, utilization, against
the channel-major gqa_scores + gqa_attn_v measured at the same shapes.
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
D = 64
SCALE = 0.125
EXP2_SCALE = float(np.float32(SCALE * math.log2(math.e)))


def _load(kernel, name):
    path = HERE / kernel / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{kernel}_{name}_chain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load("attn_scores_tm", "gen")
CYC_S = _load("attn_scores_tm", "test_attn_scores_tm").expected_cycles
CYC_P = _load("attn_softmax_tm", "test_attn_softmax_tm").expected_cycles
CYC_V = _load("attn_v_tm", "test_attn_v_tm").expected_cycles

#: name: (heads, kv_heads, lq, lk, mask kind or None)
CALLS = {
    "prefix": (3, 1, 241, 241, "prefix"),
    "expert_self": (6, 2, 50, 291, "self"),
    "expert_cross": (3, 1, 50, 241, "cross"),
    "siglip_mha": (3, 3, 256, 256, None),
}


def eager_attention(q, k, v, keep, heads, kv):
    """q [lq, heads * 64], k / v [lk, kv * 64] token-major, keep [lq, lk] or
    None; o [lq, heads * 64]."""
    group = heads // kv
    lq, lk = q.shape[0], k.shape[0]
    qh = torch.from_numpy(q).double().reshape(lq, heads, D).transpose(0, 1)
    kh = torch.from_numpy(k).double().reshape(lk, kv, D).transpose(0, 1).repeat_interleave(group, 0)
    vh = torch.from_numpy(v).double().reshape(lk, kv, D).transpose(0, 1).repeat_interleave(group, 0)
    s = qh @ kh.transpose(1, 2) * SCALE
    if keep is not None:
        s = s.masked_fill(~torch.from_numpy(keep)[None], torch.finfo(torch.float32).min)
    o = torch.softmax(s, dim=-1) @ vh  # [h, lq, d]
    return o.transpose(0, 1).reshape(lq, heads * D).numpy()


def run_chain(q, k, v, keep, heads, kv):
    """The three steps on one Chain; returns (o, per-step cycles)."""
    lq, lk = q.shape[0], k.shape[0]
    tq = -(-heads // 2)
    masked = keep is not None
    chain = Chain(FP32)
    ins = {"q": GEN.q_rows(q, tq), "k": GEN.to_cm(k)}
    if masked:
        ins["m"] = GEN.mask_bias(keep).astype(np.float32)
    dims = {"heads": heads, "kv_heads": kv, "lq": lq, "lk": lk}
    scores = chain.run(
        load_manifest(HERE / "attn_scores_tm"), {**dims, "masked": masked}, ins, check=True
    )
    assert scores.result.passed, scores.result.describe()
    soft = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": lq, "lk": lk, "exp2_scale": EXP2_SCALE},
        {"s": scores.resident["s"]},
        check=True,
    )
    assert soft.result.passed, soft.result.describe()
    out = chain.run(
        load_manifest(HERE / "attn_v_tm"),
        dims,
        {"p": soft.resident["p"], "v": GEN.to_cm(v)},
        check=True,
    )
    assert out.result.passed, out.result.describe()
    cycles = (scores.result.cycles, soft.result.cycles, out.result.cycles)
    p = GEN.from_pairs(np.asarray(soft.result.outputs["p"]), heads, lq, lk)
    return np.asarray(out.result.outputs["o"], np.float64), p, cycles


@pytest.mark.parametrize("name", CALLS)
def test_the_chain_matches_eager_attention(name):
    heads, kv, lq, lk, kind = CALLS[name]
    rng = np.random.default_rng(lq * 1000 + lk)
    keep = GEN.allowed(kind, lq, lk, rng) if kind else None
    q = rng.normal(0, 1, (lq, heads * D)).astype(np.float32)
    k = rng.normal(0, 1, (lk, kv * D)).astype(np.float32)
    v = rng.uniform(-1, 1, (lk, kv * D)).astype(np.float32)

    o, p, cycles = run_chain(q, k, v, keep, heads, kv)

    want = eager_attention(q, k, v, keep, heads, kv)
    np.testing.assert_allclose(o, want, rtol=1e-4, atol=2e-5)
    assert cycles == (
        CYC_S(heads, kv, lq, lk, kind is not None),
        CYC_P(heads, lq, lk),
        CYC_V(heads, kv, lq, lk),
    )
    # Not degenerate: attention is peaked, the mask matters (masked keys get
    # exactly 0; a padding query, all keys masked, is uniform, as torch's
    # finfo.min fill gives).
    assert p.max() > 5.0 / lk
    if keep is not None:
        live = keep.any(axis=1)
        assert 0.05 < 1 - keep.mean() < 0.95
        np.testing.assert_array_equal(p[:, ~keep & live[:, None]], 0.0)
        np.testing.assert_allclose(p[:, ~live], 1.0 / lk, rtol=1e-5)
        unmasked = eager_attention(q, k, v, None, heads, kv)
        assert np.abs(unmasked - want).max() > 1e-2, "the mask does not change the output"
    macs = 2 * heads * lq * lk * D
    print(f"{name}: cycles {cycles} = {sum(cycles)}, utilization {macs / (128 * sum(cycles)):.1%}")


#: The four SmolVLA attention calls at full size: (heads, kv, lq, lk, masked),
#: and gqa_scores + gqa_attn_v measured at the same shape (benchmark points,
#: softmax_columns not included) -- SigLIP from their header formulas.
FULL = {
    "siglip (x12 x3)": (12, 12, 1024, 1024, False, 6_506_496 + 6_346_961),
    "vlm prefix (x16)": (15, 5, 241, 241, True, 477_925 + 468_565),
    "expert self (x80)": (15, 5, 50, 291, True, 195_131 + 189_839),
    "expert cross (x80)": (15, 5, 50, 241, True, 161_781 + 157_199),
}


def table():
    rows = []
    for name, (heads, kv, lq, lk, masked, cm) in FULL.items():
        s, p, v = CYC_S(heads, kv, lq, lk, masked), CYC_P(heads, lq, lk), CYC_V(heads, kv, lq, lk)
        sol = heads * lq * lk * D * 2 / 128
        rows.append((name, s, p, v, s + p + v, sol, sol / (s + p + v), sol / cm))
    return rows


def test_full_size_table():
    """Token-major beats channel-major at the expert's 50 queries and keeps
    the prefix within the softmax's cost; every shape at its tile floor."""
    rows = {r[0]: r for r in table()}
    util = {name: r[6] for name, r in rows.items()}
    assert util["siglip (x12 x3)"] > 0.95
    assert util["vlm prefix (x16)"] > 0.88
    assert util["expert cross (x80)"] > 0.88
    assert util["expert self (x80)"] > 0.71
    assert rows["expert self (x80)"][7] < 0.6 < util["expert self (x80)"]
    print("| call | scores | softmax | P.V | total | SOL | util | channel-major (no softmax) |")
    for name, s, p, v, tot, sol, u, ucm in table():
        print(f"| {name} | {s} | {p} | {v} | {tot} | {sol:.0f} | {u:.1%} | {ucm:.1%} |")
