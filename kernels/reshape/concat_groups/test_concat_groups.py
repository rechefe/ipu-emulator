"""concat_groups: the pinned cycle count, one binary, and every row of both
inputs at its own place."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_are_a_word_a_row_and_two_a_group(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        assert result.cycles == formula(case.values), case.name


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


def test_it_is_numpys_concatenation_along_the_channels(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    ins = inputs_for(case, plan_case(kernel, case.values, FP32, case=case.decl)).tensors
    a, b = (np.asarray(ins[k], dtype=np.float32).reshape(8, 1024) for k in ("a", "b"))
    out = np.asarray(run_case(case, FP32).outputs["y"], dtype=np.float32).reshape(8, 2048)
    np.testing.assert_array_equal(out, np.concatenate((a, b), axis=1))
