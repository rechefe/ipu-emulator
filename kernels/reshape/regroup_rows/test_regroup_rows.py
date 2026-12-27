"""regroup_rows: the pinned cycle count, one program each way, junk past the
vectors kept out, and split then join gives the rows back."""

from __future__ import annotations

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_are_a_word_a_vector_split_and_two_joined(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        assert result.cycles == formula(plan.params), case.name


def test_every_case_renders_one_program_each_way(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 2
