"""A causal 256 x 256 attention as two query-block calls with kv_tiles, against
one full masked torch attention in float64 (2 heads, 1 KV head, head_dim 64).

Block 0 is queries 0..127 over the first 128 keys (lk 128), block 1 queries
128..255 over all 256 keys, both on the one K^T / V^T layout of 2 key tiles
(kv_tiles = 2) and the one 256-wide mask rows. Each block runs scores ->
softmax -> P.V on a Chain; the two outputs stacked must equal the full call.
Run for the head-pair kernels (attn_scores_tm / attn_v_tm) and the any-head_dim
pair (attn_scores_hd / attn_v_hd).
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
D, SCALE = 64, 0.125
EXP2_SCALE = float(np.float32(SCALE * math.log2(math.e)))
L, BLOCK, KT = 256, 128, 2
HEADS, KV = 2, 1


def _load(kernel, name):
    spec = importlib.util.spec_from_file_location(
        f"{kernel}_{name}_kvt", HERE / kernel / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load("attn_scores_tm", "gen")


def eager(q, k, v, keep):
    qh = torch.from_numpy(q).double().reshape(L, HEADS, D).transpose(0, 1)
    kh = (
        torch.from_numpy(k)
        .double()
        .reshape(L, KV, D)
        .transpose(0, 1)
        .repeat_interleave(HEADS // KV, 0)
    )
    vh = (
        torch.from_numpy(v)
        .double()
        .reshape(L, KV, D)
        .transpose(0, 1)
        .repeat_interleave(HEADS // KV, 0)
    )
    s = (qh @ kh.transpose(1, 2) * SCALE).masked_fill(~torch.from_numpy(keep)[None], -1e30)
    return (torch.softmax(s, -1) @ vh).transpose(0, 1).reshape(L, HEADS * D).numpy()


def run_block(pair, q, k_cm, v_cm, mask, first):
    """Query block from `first`, q [128, heads * 64], mask [128, 256]; returns (o, cycles)."""
    scores_k, v_k = pair
    chain, lq, lk = Chain(FP32), BLOCK, first + BLOCK
    dims = {"heads": HEADS, "kv_heads": KV, "lq": lq, "lk": lk, "kv_tiles": KT}
    tq = -(-HEADS // 2)
    sc = chain.run(
        load_manifest(HERE / scores_k),
        {**dims, "masked": True},
        {"q": GEN.q_rows(q, tq), "k": k_cm, "m": mask},
        check=True,
    )
    assert sc.result.passed, f"{scores_k} block {first}: {sc.result.describe()}"
    sm = chain.run(
        load_manifest(HERE / "attn_softmax_tm"),
        {"heads": HEADS, "lq": lq, "lk": lk, "exp2_scale": EXP2_SCALE},
        {"s": sc.resident["s"]},
        check=True,
    )
    assert sm.result.passed, f"softmax block {first}: {sm.result.describe()}"
    pv = chain.run(
        load_manifest(HERE / v_k),
        dims,
        {"e": sm.resident["e"], "rv": sm.resident["rv"], "v": v_cm},
        check=True,
    )
    assert pv.result.passed, f"{v_k} block {first}: {pv.result.describe()}"
    cyc = (sc.result.cycles, sm.result.cycles, pv.result.cycles)
    return np.asarray(pv.result.outputs["o"], np.float64), cyc


@pytest.mark.parametrize("pair", [("attn_scores_tm", "attn_v_tm"), ("attn_scores_hd", "attn_v_hd")])
def test_two_query_blocks_equal_the_full_causal_call(pair):
    rng = np.random.default_rng(256)
    q = rng.normal(0, 1, (L, HEADS * D)).astype(np.float32)
    k = rng.normal(0, 1, (L, KV * D)).astype(np.float32)
    v = rng.uniform(-1, 1, (L, KV * D)).astype(np.float32)
    keep = GEN.allowed("causal", L, L, rng)
    bias = GEN.mask_bias(keep).astype(np.float32)
    k_cm, v_cm = GEN.to_cm(k), GEN.to_cm(v)

    outs, cycles = [], []
    for first in (0, BLOCK):
        rows = slice(first, first + BLOCK)
        o, cyc = run_block(pair, q[rows], k_cm, v_cm, bias[rows], first)
        outs.append(o)
        cycles.append(cyc)
    got = np.concatenate(outs)
    want = eager(q, k, v, keep)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-5)
    # the mask matters: the unmasked attention is far from this one
    full = eager(q, k, v, np.ones_like(keep))
    assert np.abs(full - want).max() > 1e-2
    print(f"{pair}: cycles per block (scores, softmax, P.V) {cycles} = {sum(map(sum, cycles))}")
