"""Attention over key chunks with the online-softmax merge equals one full
softmax attention (float64 torch).

The keys split in 2-3 chunks of uneven size; each chunk runs attn_scores_hd ->
attn_softmax_tm -> attn_v_hd on its own K^T / V^T / mask columns (a normalised
o_c, its row max maxv_c and rv_c = 1 / l_c), and attn_merge_tm combines them:
o = SUM_c o_c l_c 2^(c (m_c - M)) / SUM_j l_j 2^(c (m_j - M)). One head of
256 (SAM 2's memory attention) with a query whose only allowed keys sit in
the last chunk (the other chunks' weights are exactly 0), and two heads of
128 over 130 queries (two stats rows a head).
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
from ipu_harness.params import check_params
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
HERE = Path(__file__).parent


def _load(kernel, name):
    spec = importlib.util.spec_from_file_location(
        f"{kernel}_{name}_kc", HERE / kernel / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load("attn_scores_hd", "gen")
PACK = _load("attn_merge_tm", "pack")


def eager(q, k, v, keep, heads, d):
    lq, lk = q.shape[0], k.shape[0]
    qh = torch.from_numpy(q).double().reshape(lq, heads, d).transpose(0, 1)
    kh = torch.from_numpy(k).double().reshape(lk, heads, d).transpose(0, 1)
    vh = torch.from_numpy(v).double().reshape(lk, heads, d).transpose(0, 1)
    s = (qh @ kh.transpose(1, 2) / math.sqrt(d)).masked_fill(~torch.from_numpy(keep)[None], -1e30)
    return (torch.softmax(s, -1) @ vh).transpose(0, 1).reshape(lq, heads * d).numpy()


def run_chunk(chain, heads, d, exp2_scale, qkvm, dv=None):
    """scores -> softmax -> P.V over one chunk's keys: (o, maxv, rv, cycles).
    dv: V's head_dim when it differs from Q / K's d (the folded V below)."""
    q, k, v, bias = qkvm
    lq, lk = q.shape[0], k.shape[0]
    dims = {"heads": heads, "kv_heads": heads, "head_dim": d, "lq": lq, "lk": lk}
    tq = -(-heads * d // 128)
    sc = chain.run(
        load_manifest(HERE / "attn_scores_hd"),
        {**dims, "masked": True},
        {"q": GEN.q_rows(q, tq), "k": GEN.to_cm(k), "m": bias},
        check=True,
    )
    assert sc.result.passed, sc.result.describe()
    sm = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": heads, "lq": lq, "lk": lk, "exp2_scale": exp2_scale},
        {"s": sc.resident["s"]},
        check=True,
    )
    assert sm.result.passed, sm.result.describe()
    pv = chain.run(
        load_manifest(HERE / "attn_v_hd"),
        {**dims, "head_dim": dv or d},
        {"e": sm.resident["e"], "rv": sm.resident["rv"], "v": GEN.to_cm(v)},
        check=True,
    )
    assert pv.result.passed, pv.result.describe()
    out = sm.result.outputs
    cycles = sc.result.cycles + sm.result.cycles + pv.result.cycles
    return pv.result.outputs["o"], out["maxv"], out["rv"], cycles


@pytest.mark.parametrize(
    ("heads", "d", "lq", "splits"),
    [(1, 256, 9, (128, 128, 44)), (1, 256, 9, (200, 100)), (2, 128, 130, (130, 130))],
)
def test_key_chunks_merge_to_the_full_attention(heads, d, lq, splits):
    lk = sum(splits)
    exp2_scale = float(np.float32(math.log2(math.e) / math.sqrt(d)))
    rng = np.random.default_rng(lk + lq)
    q = rng.normal(0, 1, (lq, heads * d)).astype(np.float32)
    k = rng.normal(0, 1, (lk, heads * d)).astype(np.float32)
    v = rng.uniform(-1, 1, (lk, heads * d)).astype(np.float32)
    keep = rng.random((lq, lk)) < 0.8
    keep[0] = False
    keep[0, lk - 3 :] = True  # query 0: only the last chunk's keys
    bias = GEN.mask_bias(keep).astype(np.float32)

    chain, outs, maxv, rv, cycles, start = Chain(FP32), [], [], [], [], 0
    for n in splits:
        cols = slice(start, start + n)
        o, m, r, cyc = run_chunk(chain, heads, d, exp2_scale, (q, k[cols], v[cols], bias[:, cols]))
        outs.append(o)
        maxv.append(m)
        rv.append(r)
        cycles.append(cyc)
        start += n
    merge = chain.run(
        load_manifest(HERE / "attn_merge_tm"),
        {"chunks": len(splits), "heads": heads, "head_dim": d, "lq": lq, "exp2_scale": exp2_scale},
        {"oc": PACK.stack(outs), "mc": PACK.stack(maxv), "rc": PACK.stack(rv)},
        check=True,
    )
    assert merge.result.passed, merge.result.describe()
    got = np.asarray(merge.result.outputs["o"], np.float64)
    want = eager(q, k, v, keep, heads, d)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-5)
    # the merge matters: the chunks' plain mean is far from the attention
    assert np.abs(np.mean(np.asarray(outs, np.float64), 0) - want).max() > 1e-2
    print(f"{splits}: chunk cycles {cycles}, merge {merge.result.cycles}")


# SAM 2's memory cross-attention (one head of 256, kv_in_dim 64): V carries no
# RoPE and the softmax rows sum to 1, so
#   out_proj(P v_proj(m)) = (W_o W_v) (P m) + (W_o b_v + b_o)
# exactly: P.V and the merge run on the raw 64-channel memory (head_dim 64,
# a quarter of the MACs), the V projection disappears, and out_proj becomes a
# 64 -> 256 linear with the fused weight. Q / K (and their RoPE) are unchanged.
KERNELS = HERE.parent
GEMM = load_manifest(KERNELS / "linear" / "gemm_tm")


def sam2_cross_attention(q, mem, pos, w, x):
    """float64 SAM 2 RoPEAttention, one head (RoPE already in q; k's is a
    per-key rotation, orthogonal to the V fold): out_proj(softmax(q k^T /
    16) v) + x, k = k_proj(mem + pos), v = v_proj(mem)."""
    t = {n: torch.from_numpy(a).double() for n, a in w.items()}
    k = (torch.from_numpy(mem + pos).double()) @ t["wk"].T + t["bk"]
    v = torch.from_numpy(mem).double() @ t["wv"].T + t["bv"]
    p = torch.softmax(torch.from_numpy(q).double() @ k.T / 16.0, -1)
    return ((p @ v) @ t["wo"].T + t["bo"] + torch.from_numpy(x).double()).numpy()


def test_memory_v_fold_matches_sam2_cross_attention():
    lq, d, kv, splits = 9, 256, 64, (128, 128, 70)
    lk = sum(splits)
    rng = np.random.default_rng(64)
    f = lambda *s, sd=1.0: rng.normal(0, sd, s).astype(np.float32)  # noqa: E731
    q, mem, pos, x = f(lq, d), f(lk, kv), f(lk, kv, sd=0.5), f(lq, d)
    w = dict(wk=f(d, kv, sd=0.125), bk=f(d, sd=0.1), wv=f(d, kv, sd=0.125), bv=f(d, sd=0.1))
    w.update(wo=f(d, d, sd=0.0625), bo=f(d, sd=0.1))
    k = ((mem + pos) @ w["wk"].T + w["bk"]).astype(np.float32)  # gemm_tm cm_out, as today
    bias = GEN.mask_bias(np.ones((lq, lk), bool)).astype(np.float32)
    exp2_scale = float(np.float32(math.log2(math.e) / math.sqrt(d)))

    chain, outs, maxv, rv, start = Chain(FP32), [], [], [], 0
    for n in splits:
        cols = slice(start, start + n)
        o, m, r, _ = run_chunk(
            chain, 1, d, exp2_scale, (q, k[cols], mem[cols], bias[:, cols]), dv=kv
        )
        outs.append(o)
        maxv.append(m)
        rv.append(r)
        start += n
    merge = chain.run(
        load_manifest(HERE / "attn_merge_tm"),
        {"chunks": len(splits), "heads": 1, "head_dim": kv, "lq": lq, "exp2_scale": exp2_scale},
        {"oc": PACK.stack(outs), "mc": PACK.stack(maxv), "rc": PACK.stack(rv)},
        check=True,
    )
    assert merge.result.passed, merge.result.describe()
    w_fold = (w["wo"].astype(np.float64) @ w["wv"]).astype(np.float32)
    b_fold = (w["wo"].astype(np.float64) @ w["bv"] + w["bo"]).astype(np.float32)
    gp = {
        "tokens": lq,
        "in_features": kv,
        "out_features": d,
        "has_bias": True,
        "has_residual": True,
    }
    out = chain.run(
        GEMM, gp, {"x": merge.result.outputs["o"], "w": w_fold, "b": b_fold, "r": x}, check=True
    )
    assert out.result.passed, out.result.describe()
    got = np.asarray(out.result.outputs["y"], np.float64)
    np.testing.assert_allclose(got, sam2_cross_attention(q, mem, pos, w, x), rtol=1e-4, atol=5e-5)


def _cyc(kernel, rel):
    spec = importlib.util.spec_from_file_location(f"kc_{kernel}", KERNELS / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.expected_cycles


def test_sam2_memory_v_fold_cycles_on_the_real_shapes():
    """One SAM 2 memory-attention layer's cross-attention V side: 4096
    queries (2 blocks of 2048) over 7 x 4096 + 64 = 28736 keys (chunks of
    8192), merged over all 4096 queries. Old: V^T = v_proj (64 -> 256,
    cm_out), P.V / merge at 256, out_proj 256 -> 256 + res. New: V^T = the
    raw memory, P.V / merge at 64, out_proj 64 -> 256 + res (W_o W_v)."""
    pv = _cyc("v", "attention/attn_v_hd/test_attn_v_hd.py")
    mg = _cyc("m", "attention/attn_merge_tm/test_attn_merge_tm.py")
    gmod = importlib.util.spec_from_file_location(
        "kc_g", KERNELS / "linear/gemm_tm/test_gemm_tm.py"
    )
    g = importlib.util.module_from_spec(gmod)
    gmod.loader.exec_module(g)
    gemm_tm = load_manifest(KERNELS / "linear" / "gemm_tm")

    def gemm(tokens, i, o, **kw):
        parts = [4096] * (tokens // 4096) + ([tokens % 4096] if tokens % 4096 else [])
        return sum(
            g.expected_cycles(
                dict(
                    check_params(
                        gemm_tm,
                        {"tokens": t, "in_features": i, "out_features": o, "has_bias": True, **kw},
                    ).params
                )
            )
            for t in parts
        )

    lk, lq = 7 * 4096 + 64, 4096
    kchunks = [8192] * (lk // 8192) + [lk % 8192]

    def side(dv):
        p = 2 * sum(pv(1, 1, dv, 2048, kk) for kk in kchunks)
        m = mg({"chunks": len(kchunks), "heads": 1, "head_dim": dv, "lq": lq, "exp2_scale": 0.09})
        return p, m, gemm(lq, dv, 256, has_residual=True)

    old_pv, old_merge, old_out = side(256)
    vproj = gemm(lk, 64, 256, cm_out=True)
    new_pv, new_merge, new_out = side(64)
    assert (old_pv, old_merge, old_out, vproj) == (238_182_736, 43_783, 2_138_121, 7_530_662)
    assert (new_pv, new_merge, new_out) == (60_150_040, 22_887, 561_161)
    old, new = old_pv + old_merge + old_out + vproj, new_pv + new_merge + new_out
    assert (old, new) == (247_895_302, 60_734_088)  # 4.08x, 187.2 M saved a layer
    # the memory encoder writes each new memory frame channel-major once (V^T)
    assert gemm(4096, 256, 64, cm_out=True) < (old - new) // 300
