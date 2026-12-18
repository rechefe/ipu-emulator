"""attn_scores_dot: the header's cycle count, exact one-hot scores across
all 4 tiles, one program for every case."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(lq, lk):
    """4 to start; per query 4 Q words + 4 a key + per tile 1 + min(T, 2)
    + 1; the phantom check 1, an odd lq 1 + T; HALT."""
    t = -(-lk // LANES)
    return 4 + lq * (5 + 4 * lk + t + min(t, 2)) + 1 + (lq % 2) * (1 + t) + 1


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p["lq"], p["lk"]), case.name


def test_one_hot_channels_sum_every_tile(kernel):
    """q[i] one-hot at channel 131 i % 512 (all 4 tiles): s[i, s] =
    k[s, channel] exactly; lanes past lk 0."""
    lq, lk = 6, 140
    q = np.zeros((lq, 512), np.float32)
    k = np.random.default_rng(3).uniform(-1, 1, (lk, 512)).astype(np.float32)
    chans = [131 * i % 512 for i in range(lq)]
    for i, c in enumerate(chans):
        q[i, c] = 1.0
    step = Chain(FP32).run(kernel, {"lq": lq, "lk": lk}, {"q": q, "k": k}, check=True)
    assert step.result.passed, step.result.describe()
    s = np.asarray(step.result.outputs["s"]).reshape(lq // 2, 2, 2, LANES)
    for i, c in enumerate(chans):
        row = s[i // 2, :, i % 2].reshape(-1)
        np.testing.assert_array_equal(row[:lk], k[:, c])
        np.testing.assert_array_equal(row[lk:], 0.0)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1
