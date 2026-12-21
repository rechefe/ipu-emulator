"""attn_v_dot: the header's cycle count, exact one-hot gathers, one program
for every case."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(head_dim, lq, lk):
    """3 to start; per (query, O tile) 3 + lk + T + min(T, 2), per query 1;
    pass 2: 3 + per query ct + 1, per rv row 1 + min(nbh, 2); HALT."""
    ct, t, nbh = head_dim // LANES, -(-lk // LANES), -(-lq // LANES)
    p1 = 3 + lq * (ct * (3 + lk + t + min(t, 2)) + 1)
    return p1 + 3 + lq * (ct + 1) + nbh + min(nbh, 2) + 1


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p["head_dim"], p["lq"], p["lk"]), case.name


def test_one_hot_e_gathers_v(kernel):
    """Query i attends only key (37 i) % lk, rv = 2^(i % 3): o[i] = rv v[key]
    exactly over all 4 O tiles and 2 key tiles."""
    lq, lk = 5, 140
    keys = 37 * np.arange(lq) % lk
    e = np.zeros((lq + 1, 2 * LANES), np.float32)
    e[np.arange(lq), keys] = 1.0
    e = e.reshape(3, 2, 2, LANES).transpose(0, 2, 1, 3).reshape(-1, LANES)
    rv = np.zeros((1, LANES), np.float32)
    rv[0, :lq] = 2.0 ** (np.arange(lq) % 3)
    v = np.random.default_rng(7).uniform(-1, 1, (lk, 512)).astype(np.float32)
    step = Chain(FP32).run(kernel, {"lq": lq, "lk": lk}, {"e": e, "rv": rv, "v": v}, check=True)
    assert step.result.passed, step.result.describe()
    o = np.asarray(step.result.outputs["o"]).reshape(lq, 512)
    np.testing.assert_array_equal(o, v[keys] * rv[0, :lq, None])


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1
