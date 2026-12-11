"""attn_scores_hd: the cycle count of the header, outputs a broken kernel could
not produce, one program for every case, and the softcap against Gemma-2's
formula in torch."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
_SOFTMAX = Path(__file__).resolve().parent.parent / "attn_softmax_tm"  # BUILD: uses


def expected_cycles(  # noqa: PLR0913 -- one argument per shape parameter
    heads, kv_heads, head_dim, lq, lk, masked, softcap=False, q_tiles=0
):
    """Per head 10 + per KV group 1 + per (head, query) 2 + T (D + masked);
    the phantom query of an odd lq 1 + T a head; 2 a 128-lane crossing of
    the head offsets; softcap: 3 + lq tq - heads (q / cap, a shorter dispatch), with a mask 2 + per head
    np (5 T + 3) + 1 (adding m / cap); 7 to start and stop."""
    t, npq = -(-lk // LANES), -(-lq // 2)
    tq = max(q_tiles, -(-heads * head_dim // LANES))
    seed = int(masked and not softcap)
    cycles = 7 + 10 * heads + heads * lq * (2 + t * (head_dim + seed))
    cycles += (lq % 2) * heads * (1 + t) + kv_heads + 2 * (heads * head_dim // LANES)
    if softcap:
        cycles += 3 + lq * tq - heads  # q / cap; one dispatch word less a head
        if masked:
            cycles += 2 + heads * (npq * (5 * t + 3) + 1)
    return cycles


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        want = expected_cycles(
            p["heads"],
            p["kv_heads"],
            p["head_dim"],
            p["lq"],
            p["lk"],
            p["masked"],
            bool(p["softcap_inv"]),
            p["q_tiles"],
        )
        assert result.cycles == want, (case.name, result.cycles, want)


def test_softcap_bounds_the_scores(cases, run_case):
    """tanh softcap: unmasked scores lie in (-1, 1) (s scale / cap before the
    softmax's cap), and are not all saturated."""
    (case,) = [c for c in cases if c.name == "softcap[masked=false]"]
    result = run_case(case, FP32)
    s = np.asarray(result.outputs["s"])
    assert np.abs(s).max() < 1.0
    assert 0.01 < np.abs(s).max()


@pytest.mark.parametrize("name", ["default", "head_dims[head_dim=72]", "mqa"])
def test_scores_are_not_degenerate(cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    result = run_case(case, FP32)
    s = np.asarray(result.outputs["s"], np.float64)
    live = s[(s > -1e29) & (s != 0.0)]
    assert live.size > 50 and live.std() > 0.5


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(_plan(kernel, c), cache).words for c in cases}
    assert len(words) == 1


def test_softcap_is_gemma2s(kernel):
    """softcap_inv = scale / cap here and exp2_scale = cap log2(e) in
    attn_softmax_tm give Gemma-2's probabilities, written from its formula:
    softmax(cap tanh(scale q k^T / cap)), masked_fill(finfo.min), each head
    of a GQA group on its KV head. The logits are large enough for the cap
    to bite."""
    heads, kv, d, lq, lk, cap = 2, 1, 64, 3, 70, 50.0
    scale = d**-0.5
    rng = np.random.default_rng(7)
    q = (rng.normal(0, 1, (lq, heads * d)) * 30).astype(np.float32)
    k = rng.normal(0, 1, (lk, kv * d)).astype(np.float32)
    keep = np.arange(lk)[None, :] <= np.arange(lk - lq, lk)[:, None]  # causal, the last lq queries
    q_rows = np.zeros((lq, LANES), np.float32)
    q_rows[:, : heads * d] = q
    params = {
        "heads": heads,
        "kv_heads": kv,
        "head_dim": d,
        "lq": lq,
        "lk": lk,
        "masked": True,
        "softcap_inv": float(np.float32(scale / cap)),
    }
    inputs = {
        "q": q_rows,
        "k": np.ascontiguousarray(k.T),
        "m": np.where(keep, 0.0, -1e30).astype(np.float32),
    }
    chain = Chain(FP32)
    scores = chain.run(kernel, params, inputs, check=True)
    assert scores.result.passed, scores.result.describe()
    exp2_scale = float(np.float32(cap * math.log2(math.e)))
    soft = chain.run(
        load_manifest(_SOFTMAX),
        {"heads": heads, "lq": lq, "lk": lk, "exp2_scale": exp2_scale},
        {"s": scores.resident["s"]},
        check=True,
    )
    assert soft.result.passed, soft.result.describe()
    # e: row ((h np + p) T + kt) 2 + m holds query 2 p + m; rv[h, i]: row h nbh + i // 128, lane i % 128
    t, npq = -(-lk // LANES), -(-lq // 2)
    e = np.asarray(soft.result.outputs["e"], np.float64).reshape(heads, npq, t, 2, LANES)
    e = e.transpose(0, 1, 3, 2, 4).reshape(heads, 2 * npq, t * LANES)[:, :lq, :lk]
    rv = np.asarray(soft.result.outputs["rv"], np.float64).reshape(heads, -1)[:, :lq]
    got = e * rv[:, :, None]

    qh = torch.from_numpy(q).double().reshape(lq, heads, d).transpose(0, 1)
    kh = torch.from_numpy(k).double().reshape(lk, kv, d).transpose(0, 1)
    w = qh @ kh.repeat_interleave(heads // kv, 0).transpose(1, 2) * scale
    blocked = ~torch.from_numpy(keep)[None]
    fill = torch.finfo(torch.float32).min
    want = torch.softmax((cap * torch.tanh(w / cap)).masked_fill(blocked, fill), dim=-1)
    np.testing.assert_allclose(got, want.numpy(), rtol=1e-4, atol=1e-6)
    plain = torch.softmax(w.masked_fill(blocked, fill), dim=-1)
    assert (plain - want).abs().max() > 0.05, "the cap does not change the probabilities"
