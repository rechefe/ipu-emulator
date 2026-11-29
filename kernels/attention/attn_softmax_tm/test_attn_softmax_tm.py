"""attn_softmax_tm: the header's cycle count, probabilities a broken kernel
could not produce, one program for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.chain import Chain
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(heads, lq, lk):
    """10 words a (query pair, key tile); per batch of up to 64 pairs 15 (11
    with one tile), one more for a full batch; 3 to start and stop."""
    t, pairs = -(-lk // LANES), heads * -(-lq // 2)
    return 10 * pairs * t + 3 + -(-pairs // 64) * (15 if t > 1 else 11) + pairs // 64


def _rows(p, lq, lk):
    """Pair-interleaved rows -> [heads, lq, 128 T] (real queries only)."""
    t, npq = -(-lk // LANES), -(-lq // 2)
    x = np.asarray(p).reshape(-1, npq, t, 2, LANES).transpose(0, 1, 3, 2, 4)
    return x.reshape(-1, 2 * npq, t * LANES)[:, :lq]


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


@pytest.mark.parametrize(
    "name", ["default", "expert_self", "siglip", "shapes", "full_batches", "large_logits"]
)
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        assert result.cycles == expected_cycles(p["heads"], p["lq"], p["lk"]), case.name


def test_probabilities_are_not_degenerate(kernel, cases, run_case):
    """Prefix mask: rows sum to 1, masked keys get exactly 0, lanes past lk
    0, a fully masked (padding) query is uniform, attention is peaked."""
    (case,) = [c for c in cases if c.name == "default"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    lq = lk = 241
    p = _rows(result.outputs["p"], lq, lk)
    s = _rows(inputs_for(case, _plan(kernel, case)).tensors["s"], lq, lk)
    np.testing.assert_allclose(p[..., :lk].sum(-1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(p[..., lk:], 0.0)
    masked = s[..., :lk] < -1e29
    full = masked.all(-1)
    partly = masked & ~full[..., None]
    assert full.any() and partly.any()
    np.testing.assert_array_equal(p[..., :lk][partly], 0.0)
    np.testing.assert_allclose(p[full][:, :lk], 1.0 / lk, rtol=1e-5)
    assert p.max() > 10.0 / lk


def test_a_masked_row_is_uniform_and_the_max_is_exact(kernel):
    """Query 0 all -1e30 (uniform), query 1 one huge logit (5000: exp2
    stays finite only with the max subtracted), query 2 two keys tied at
    the top."""
    lq, lk, t = 3, 200, 2
    s = np.zeros((4, lk), np.float32)
    s[0] = -1e30
    s[1] = np.linspace(-1.0, 1.0, lk)
    s[1, 77] = 5000.0
    s[2, [3, 150]] = 400.0
    buf = np.zeros((2, 2, t * LANES), np.float32)
    buf[..., :lk] = s.reshape(2, 2, lk)
    rows = buf.reshape(2, 2, t, LANES).transpose(0, 2, 1, 3).reshape(-1, LANES)
    step = Chain(FP32).run(kernel, {"heads": 1, "lq": lq, "lk": lk}, {"s": rows}, check=True)
    assert step.result.passed, step.result.describe()
    p = _rows(step.result.outputs["p"], lq, lk)[0]
    np.testing.assert_allclose(p[0, :lk], 1.0 / lk, rtol=1e-6)
    assert p[1, 77] == pytest.approx(1.0)
    assert p[2, 3] == pytest.approx(0.5, rel=1e-5)
    assert p[2, 150] == pytest.approx(0.5, rel=1e-5)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(_plan(kernel, c), cache).words for c in cases}
    assert len(words) == 1
