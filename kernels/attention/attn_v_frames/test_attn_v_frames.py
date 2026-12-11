"""attn_v_frames: the header's cycle count, one program for every case."""

from __future__ import annotations

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import PlanError, check_params, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def expected_cycles(frames, pixels, causal=1):
    """3 to start; per frame 3 (+ 1 not causal), the dispatch (k words), per
    query 4 k + 1 (+ 1 at k = 4), per row of 32 queries 1, 1 + 2 to step the
    frame; HALT."""
    cycles = 3
    for t in range(frames):
        k = t + 1 if causal else frames
        cycles += 3 + (not causal) + k + pixels * (4 * k + 1 + (k == 4)) + pixels // 32 + 3
    return cycles + 1


def test_cycles_follow_the_header_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        want = expected_cycles(p["frames"], p["pixels"], p["causal"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    words = {assemble(plan_case(kernel, c.values, FP32, case=c.decl), cache).words for c in cases}
    assert len(words) == 1


def test_pixels_are_whole_rows_of_32(kernel):
    """pixels must be a multiple of 32 (a y row is 32 pixels); the largest
    accepted is 8160."""
    with pytest.raises(PlanError, match="is not a multiple of 32"):
        check_params(kernel, {"frames": 4, "pixels": 40})
    check_params(kernel, {"frames": 4, "pixels": 8160})
