"""attn_scores_hd: the cycle count of the header, outputs a broken kernel could
not produce, one program for every case (one more with batches), stacked
batches against one call a batch, the head sizes it refuses, and the softcap
against Gemma-2's formula in torch."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.manifest import load_manifest
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
_SOFTMAX = Path(__file__).resolve().parent.parent / "attn_softmax_tm"  # BUILD: uses


def expected_cycles(  # noqa: PLR0913 -- one argument per shape parameter
    heads, kv_heads, head_dim, lq, lk, masked, softcap=False, q_tiles=0, batch=1
):
    """Per head 10 + per KV group 1 + per (head, query) 2 + T (D + masked);
    the phantom query of an odd lq 1 + T a head; 2 a 128-lane crossing of
    the head offsets; softcap: 3 + lq tq - heads (q / cap, a shorter dispatch), with a mask 2 + per head
    np (5 T + 3) + 1 (adding m / cap); 7 to start and stop. batch > 1: that a
    batch, 3 more (4 when the heads fill the last Q tile), 1 more a KV group;
    of the softcap, 1 (and 2 with a mask) are once a call."""
    t, npq = -(-lk // LANES), -(-lq // 2)
    tq = max(q_tiles, -(-heads * head_dim // LANES))
    seed = int(masked and not softcap)
    cycles = 10 * heads + heads * lq * (2 + t * (head_dim + seed))
    cycles += (lq % 2) * heads * (1 + t) + kv_heads + 2 * (heads * head_dim // LANES)
    once = 7
    if softcap:
        cycles += 2 + lq * tq - heads  # q / cap; one dispatch word less a head
        once += 1
        if masked:
            cycles += heads * (npq * (5 * t + 3) + 1)
            once += 2
    if batch > 1:
        cycles += 3 + (heads * head_dim % LANES == 0) + kv_heads
    return once + batch * cycles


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
            p["batch"],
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
    """One program without batches, one with: a batch count is a register's."""
    cache = AssemblyCache()
    words = {True: set(), False: set()}
    for plan in (_plan(kernel, c) for c in cases):
        words[plan.params["batch"] > 1].add(assemble(plan, cache).words)
    assert {batched: len(programs) for batched, programs in words.items()} == {True: 1, False: 1}


@pytest.mark.parametrize("head_dim", [130, 192, 254])
def test_a_head_over_three_row_tiles_is_refused(kernel, head_dim):
    with pytest.raises(PlanError, match="wide"):
        plan_case(kernel, _small(head_dim=head_dim), FP32)


@pytest.mark.parametrize("padded", [{"kv_tiles": 2}, {"q_tiles": 3}])
def test_batches_of_a_padded_layout_are_refused(kernel, padded):
    plan_case(kernel, _small(**padded), FP32)
    with pytest.raises(PlanError, match="dense"):
        plan_case(kernel, _small(batch=2, **padded), FP32)


def _small(**values):
    return {"heads": 4, "kv_heads": 2, "head_dim": 60, "lq": 3, "lk": 20, "masked": False} | values


@pytest.mark.parametrize(
    ("heads", "kv", "d", "lq", "lk"),
    [(4, 4, 36, 5, 130), (4, 2, 60, 4, 16), (2, 1, 64, 3, 9), (3, 1, 128, 1, 20)],
)
def test_batches_are_calls_of_their_own(kernel, heads, kv, d, lq, lk):
    """The rows of a call over 3 stacked batches are, bit for bit, those of a
    call a batch on its own Q rows and K^T channels."""
    batch, rng = 3, np.random.default_rng(3)
    tq = -(-heads * d // LANES)
    q = np.zeros((batch, lq, LANES * tq), np.float32)
    q[:, :, : heads * d] = rng.uniform(-1, 1, (batch, lq, heads * d))
    k = rng.uniform(-1, 1, (batch, kv * d, lk)).astype(np.float32)
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk, "masked": False}

    def scores(q, k, **more):
        step = Chain(FP32).run(kernel, params | more, {"q": q, "k": k}, check=True)
        assert step.result.passed, step.result.describe()
        return np.asarray(step.result.outputs["s"])

    stacked = scores(q.reshape(batch * lq, -1), k.reshape(-1, lk), batch=batch)
    alone = np.concatenate([scores(q[b], k[b]) for b in range(batch)])
    np.testing.assert_array_equal(stacked, alone)
    assert np.abs(stacked).max() > 0.5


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
