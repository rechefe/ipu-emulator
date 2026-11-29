"""attn_v_tm: the header's cycle count, outputs a broken kernel could not
produce (a one-hot P gathers V exactly; O's padding lanes are 0), one program
for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128
D = 64


def expected_cycles(heads, kv_heads, lq, lk):
    """Pass 1: 6 to start, per query pair of a head 128 T + 1, per KV group
    1 (2 but the last). Pass 2: 3 to start; per head pair 1 + 4 (lq // 2) +
    1 (+ 2 for an odd lq) + 2 (+ 2 but the last), then 1; the lone head of
    odd heads 1 + 2 (lq // 2) + 1 (+ 1); HALT."""
    t, npq = -(-lk // LANES), -(-lq // 2)
    npf, lodd, npr = lq // 2, lq % 2, heads // 2
    cycles = 6 + heads * npq * (128 * t + 1) + kv_heads + (kv_heads - 1) + 3
    for j in range(npr):
        cycles += 1 + 4 * npf + 1 + 2 * lodd + 2 + 2 * (j + 1 < npr)
    cycles += 1 if npr else 0
    cycles += (1 + 2 * npf + 1 + lodd) if heads % 2 else 0
    return cycles + 1


def pairs_layout(per_head):
    """[heads, lq, lk] -> attn_softmax_tm's pair-interleaved rows."""
    heads, lq, lk = per_head.shape
    t, npq = -(-lk // LANES), -(-lq // 2)
    buf = np.zeros((heads, 2 * npq, t * LANES), np.float32)
    buf[:, :lq, :lk] = per_head
    return buf.reshape(heads, npq, 2, t, LANES).transpose(0, 1, 3, 2, 4).reshape(-1, LANES)


@pytest.mark.parametrize("name", ["expert_self", "siglip", "groups", "gqa", "shapes"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["heads"], p["kv_heads"], p["lq"], p["lk"])
        assert result.cycles == want, (case.name, result.cycles, want)


@pytest.mark.parametrize(
    ("heads", "kv", "lq", "lk"), [(5, 1, 7, 291), (4, 2, 6, 130), (3, 3, 1, 5), (6, 3, 9, 128)]
)
def test_one_hot_p_gathers_v(kernel, heads, kv, lq, lk):
    """Query i of head h attends only key (3 i + 7 h) % lk: o[i, 64 h + c] =
    v[64 g + c, key] exactly (a wrong key, tile, head, group, query of the
    pair or output lane shows up); O's padding lanes are exactly 0."""
    keys = (3 * np.arange(lq)[None, :] + 7 * np.arange(heads)[:, None]) % lk
    p = np.zeros((heads, lq, lk), np.float32)
    for h in range(heads):
        p[h, np.arange(lq), keys[h]] = 1.0
    v = np.random.default_rng(5).uniform(-1, 1, (kv * D, lk)).astype(np.float32)
    params = {"heads": heads, "kv_heads": kv, "lq": lq, "lk": lk}
    step = Chain(FP32).run(kernel, params, {"p": pairs_layout(p), "v": v}, check=True)
    assert step.result.passed, step.result.describe()
    o = np.asarray(step.result.outputs["o"]).reshape(lq, heads, D)
    group = heads // kv
    for h in range(heads):
        g = h // group
        np.testing.assert_array_equal(o[:, h], v[g * D : (g + 1) * D, keys[h]].T)
    raw = np.frombuffer(bytes(step.result.raw_outputs["o"]), np.float32).reshape(lq, -1)
    np.testing.assert_array_equal(raw[:, heads * D :], 0.0)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1
