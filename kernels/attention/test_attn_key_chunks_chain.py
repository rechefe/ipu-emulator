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


def run_chunk(chain, heads, d, exp2_scale, qkvm):
    """scores -> softmax -> P.V over one chunk's keys: (o, maxv, rv, cycles)."""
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
        dims,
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
