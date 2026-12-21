"""attn_scores_tm: the cycle count of the header, outputs a broken kernel could
not produce, one program for every case."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def expected_cycles(heads, kv_heads, lq, lk, masked):
    """The program's count: prologue, per head pair the set-up (one more word
    when the pair's second head starts a KV group), per token 1 + 2 T (64 +
    masked), the phantom rows of an odd lq, the KV-group step; the lone last
    head of odd heads the same with one head."""
    group, t, msk = heads // kv_heads, -(-lk // 128), int(masked)
    cycles, pos = 5, 0
    for j in range(-(-heads // 2)):
        cycles += 5 + ((pos + 1) == group)
        if j < heads // 2:
            cycles += 1 + msk + lq * (1 + 2 * t * (64 + msk)) + 2
            cycles += (lq % 2) * (1 + 2 * t) + 2
            pos += 2
            while pos >= group:
                pos -= group
                cycles += 2
            cycles += 2 + (j + 1 == -(-heads // 2))
        else:
            cycles += 3 + msk + lq * (1 + t * (64 + msk)) + 2 + (lq % 2) * (1 + t) + 1
    return cycles


def _plan(kernel, case):
    return plan_case(kernel, case.values, FP32, case=case.decl)


@pytest.mark.parametrize("name", ["expert_cross", "siglip", "groups", "gqa", "shapes"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = _plan(kernel, case).params
        want = expected_cycles(p["heads"], p["kv_heads"], p["lq"], p["lk"], p["masked"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_the_row_loop_is_at_the_mult_floor(kernel, cases, run_case):
    """SigLIP-like (no mask): per useful 128-key tile 64 MAC words, the rest
    (a Q load a token and head pair, set-up) under 2%."""
    (case,) = [c for c in cases if c.name == "siglip"]
    result = run_case(case, FP32)
    p = _plan(kernel, case).params
    floor = p["heads"] * p["lq"] * -(-p["lk"] // 128) * 64
    assert floor <= result.cycles <= 1.02 * floor, (result.cycles, floor)


def test_scores_are_not_degenerate(kernel, cases, run_case):
    """The SmolVLA prefix case: the mask is applied (masked keys at -1e30,
    the rest O(1)), heads differ, scores spread."""
    (case,) = [c for c in cases if c.name == "default"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    s = np.asarray(result.outputs["s"], np.float64)
    m = inputs_for(case, _plan(kernel, case)).tensors["m"]
    live = s[s > -1e29]
    assert (s < -1e29).mean() > 0.05, "the mask is not applied"
    assert 0.5 < live.std() < 10.0
    blocks = s.reshape(3, -1)
    assert np.abs(blocks[0] - blocks[1]).max() > 0.1, "two heads give the same scores"
    assert (m < 0).any() and (m == 0).any()


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    texts = set()
    for case in cases:
        texts.add(assemble(_plan(kernel, case), cache).words)
    assert len(texts) == 1
