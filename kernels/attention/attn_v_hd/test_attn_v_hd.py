"""attn_v_hd: the header's cycle count, outputs a broken kernel could not
produce (a one-hot e gathers V exactly, scaled by rv; O's padding lanes are
0), one program for every case (one more with batches), stacked batches
against one call a batch, the head sizes it refuses."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(heads, kv_heads, head_dim, lq, lk, batch=1):
    """hv = heads * ncb virtual heads of w channels (D = 256: 2 of 128).
    Pass 1: 5 + per virtual head 2 + per (virtual head, query) 4 + T (w + 1)
    + per virtual head end 4 (D = 256: 4 / 6) + per KV group 1. Pass 2: 5 (6
    with one block) + per query 7 + 3 hv + 2 per full O row + 1 for a partial
    last one + 1 per 128 queries; HALT. batch > 1: pass 1 over every batch's
    heads, pass 2's queries a batch, and 2 a batch to step to the next."""
    t = -(-lk // LANES)
    w = min(head_dim, LANES)
    ncb = head_dim // w
    hv, hd = heads * ncb, heads * head_dim
    ends = 4 * hv if ncb == 1 else 10 * heads
    p1 = 5 + batch * (2 * hv + hv * lq * (4 + t * (w + 1)) + ends + kv_heads)
    per_q = 7 + 3 * hv + 2 * (hd // LANES) + (hd % LANES != 0)
    p2 = 5 + (ncb == 1) + batch * (lq * per_q + lq // 128 + 2 * (batch > 1))
    return p1 + p2 + 1


def pairs_layout(per_head):
    heads, lq, lk = per_head.shape
    t, npq = -(-lk // LANES), -(-lq // 2)
    buf = np.zeros((heads, 2 * npq, t * LANES), np.float32)
    buf[:, :lq, :lk] = per_head
    return buf.reshape(heads, npq, 2, t, LANES).transpose(0, 1, 3, 2, 4).reshape(-1, LANES)


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        shape = (p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"], p["batch"])
        want = expected_cycles(*shape)
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize(
    ("heads", "kv", "d", "lq", "lk"),
    [
        (5, 1, 72, 3, 140),
        (4, 2, 48, 2, 7),
        (2, 1, 256, 3, 9),
        (3, 3, 96, 1, 5),
        (2, 2, 128, 2, 130),
    ],
)
def test_one_hot_e_gathers_v(kernel, heads, kv, d, lq, lk):
    """Query i of head h attends only key (3 i + 7 h) % lk with rv = 2^((h +
    i) % 3): o[i, D h + c] = rv * v[D g + c, key] exactly, across straddling
    heads and both halves of a 256 head; lanes past heads D are 0."""
    keys = (3 * np.arange(lq)[None, :] + 7 * np.arange(heads)[:, None]) % lk
    e = np.zeros((heads, lq, lk), np.float32)
    for h in range(heads):
        e[h, np.arange(lq), keys[h]] = 1.0
    v = np.random.default_rng(5).uniform(-1, 1, (kv * d, lk)).astype(np.float32)
    npq = (lq + 1) // 2
    nbh = (npq + 63) // 64
    scale = 2.0 ** ((np.arange(heads)[:, None] + np.arange(lq)[None, :]) % 3)
    rv = np.zeros((heads, nbh * 128), np.float32)
    rv[:, :lq] = scale
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk}
    ins = {"e": pairs_layout(e), "rv": rv.reshape(-1, LANES), "v": v}
    step = Chain(FP32).run(kernel, params, ins, check=True)
    assert step.result.passed, step.result.describe()
    o = np.asarray(step.result.outputs["o"]).reshape(lq, heads, d)
    group = heads // kv
    for h in range(heads):
        g = h // group
        want = v[g * d : (g + 1) * d, keys[h]].T * scale[h][:, None]
        np.testing.assert_array_equal(o[:, h], want)
    raw = np.frombuffer(bytes(step.result.raw_outputs["o"]), np.float32).reshape(lq, -1)
    np.testing.assert_array_equal(raw[:, heads * d :], 0.0)


def test_every_case_renders_one_program(kernel, cases):
    """One program without batches, one with: a batch count is a register's."""
    cache = AssemblyCache()
    words = {True: set(), False: set()}
    for plan in (plan_case(kernel, c.values, FP32, case=c.decl) for c in cases):
        words[plan.params["batch"] > 1].add(assemble(plan, cache).words)
    assert {batched: len(programs) for batched, programs in words.items()} == {True: 1, False: 1}


@pytest.mark.parametrize("head_dim", [130, 192, 254])
def test_a_head_between_one_row_and_two_is_refused(kernel, head_dim):
    params = {"heads": 2, "kv_heads": 1, "head_dim": head_dim, "lq": 3, "lk": 20}
    with pytest.raises(PlanError, match="ncb"):
        plan_case(kernel, params, FP32)


@pytest.mark.parametrize(
    ("heads", "kv", "d", "lq", "lk"),
    [(4, 4, 36, 5, 130), (4, 2, 60, 4, 16), (2, 1, 64, 130, 9), (2, 1, 256, 3, 20)],
)
def test_batches_are_calls_of_their_own(kernel, heads, kv, d, lq, lk):
    """O's rows of a call over 3 stacked batches are, bit for bit, those of a
    call a batch on its own heads' rows."""
    batch, rng = 3, np.random.default_rng(3)
    e = rng.uniform(0.01, 1, (batch, heads, lq, lk)).astype(np.float32)
    v = rng.uniform(-1, 1, (batch, kv * d, lk)).astype(np.float32)
    rv = np.zeros((batch, heads, -(-lq // LANES) * LANES), np.float32)
    rv[..., :lq] = 1 / e.sum(axis=-1)
    params = {"heads": heads, "kv_heads": kv, "head_dim": d, "lq": lq, "lk": lk}

    def output(e, rv, v, **more):
        ins = {"e": pairs_layout(e), "rv": rv.reshape(-1, LANES), "v": v}
        step = Chain(FP32).run(kernel, params | more, ins, check=True)
        assert step.result.passed, step.result.describe()
        return np.asarray(step.result.outputs["o"])

    stacked = output(e.reshape(-1, lq, lk), rv, v.reshape(-1, lk), batch=batch)
    alone = np.concatenate([output(e[b], rv[b], v[b]) for b in range(batch)])
    np.testing.assert_array_equal(stacked, alone)
    assert np.abs(stacked).max() > 0.01


def test_what_lies_past_the_values_reaches_no_output(kernel, cases):
    """Pass 1 ends on the row after V^T's last, which once made pass 2's zero
    row: NaN * 0, and every output NaN."""
    (case,) = [c for c in cases if c.name == "default"]
    inputs = inputs_for(case, plan_case(kernel, case.values, FP32, case=case.decl)).tensors
    chain = Chain(FP32)
    chain.model.write_xmem(0, b"\xff" * (1 << 21))  # NaN in every lane not written
    step = chain.run(kernel, dict(case.values), dict(inputs), check=True)
    assert step.result.passed, step.result.describe()
