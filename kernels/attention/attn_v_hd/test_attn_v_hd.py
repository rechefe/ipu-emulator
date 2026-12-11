"""attn_v_hd: the header's cycle count, outputs a broken kernel could not
produce (a one-hot e gathers V exactly, scaled by rv; O's padding lanes are
0), one program for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(heads, kv_heads, head_dim, lq, lk):
    """hv = heads * ncb virtual heads of w channels (D = 256: 2 of 128).
    Pass 1: 5 + per virtual head 2 + per (virtual head, query) 4 + T (w + 1)
    + per virtual head end 4 (D = 256: 4 / 6) + per KV group 1. Pass 2: 5 (6
    with one block) + per query 7 + 3 hv + 2 per full O row + 1 for a partial
    last one + 1 per 128 queries; HALT."""
    t = -(-lk // LANES)
    w = min(head_dim, LANES)
    ncb = head_dim // w
    hv, hd = heads * ncb, heads * head_dim
    ends = 4 * hv if ncb == 1 else 10 * heads
    p1 = 5 + 2 * hv + hv * lq * (4 + t * (w + 1)) + ends + kv_heads
    per_q = 7 + 3 * hv + 2 * (hd // LANES) + (hd % LANES != 0)
    p2 = 5 + (ncb == 1) + lq * per_q + lq // 128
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
        want = expected_cycles(p["heads"], p["kv_heads"], p["head_dim"], p["lq"], p["lk"])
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
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1
