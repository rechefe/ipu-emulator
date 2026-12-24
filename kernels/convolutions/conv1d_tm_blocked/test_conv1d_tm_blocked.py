"""conv1d_tm_blocked: its cycle count, one binary, and the single weight pass it is
for, at DP3's shapes."""

from __future__ import annotations

import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import PlanError, plan_case
from ipu_harness.registry import default_registry
from ipu_harness.tables import declared
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_follow_the_formula(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        if case.decl.tier == "nightly":
            continue
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        assert result.cycles == formula(plan.params), case.name


def test_every_case_renders_one_program(kernel, cases):
    """Every shape is a CR."""
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


@pytest.mark.parametrize(
    "asked",
    [
        {"cin": 512, "cout": 512, "t_in": 16, "k": 5, "pad": 2},
        {"cin": 1024, "cout": 1024, "t_in": 8, "k": 5, "pad": 2},
        {"cin": 2048, "cout": 2048, "t_in": 4, "k": 5, "pad": 2},
        {"cin": 4096, "cout": 1024, "t_in": 4, "k": 5, "pad": 2},
    ],
)
def test_the_weights_are_read_once(kernel, asked):
    """Where conv1d_tm reads them once an output step, at under 0.5% more cycles."""
    base = default_registry().kernel("conv1d_tm")
    mine, theirs = (plan_case(k, asked, FP32) for k in (kernel, base))
    w = declared(mine)["w"]
    assert w.repetitions == 1
    assert w.jump_back < 2048  # three banks
    assert declared(theirs)["w"].repetitions > 1
    assert cycle_formula(kernel)(mine.params) <= 1.005 * cycle_formula(base)(theirs.params)


def test_a_last_input_tile_of_one_lane_is_refused(kernel):
    with pytest.raises(PlanError):
        plan_case(kernel, {"cin": 129, "cout": 8, "t_in": 4, "k": 1}, FP32)
