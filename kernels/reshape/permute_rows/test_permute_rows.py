"""permute_rows: the cycle count of cycles.py, one binary, and the 2 x 2 patch unfold
it is for (and back)."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_are_a_word_a_row_and_one_a_loop_pass(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        assert result.cycles == formula(plan.params), case.name


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


def test_it_unfolds_and_folds_two_by_two_patches(kernel, cases, run_case):
    """[8, 2, 8, 2] pixels of two rows -> [2, 2, 8, 8]; ``fold`` the inverse."""
    for name, shape, axes in (
        ("default", (8, 2, 8, 2, 2, 128), (1, 3, 0, 2, 4, 5)),
        ("fold", (2, 2, 8, 8, 2, 128), (2, 0, 3, 1, 4, 5)),
    ):
        (case,) = [c for c in cases if c.name == name]
        plan = plan_case(kernel, case.values, FP32, case=case.decl)
        x = np.asarray(inputs_for(case, plan).tensors["x"], dtype=np.float32)
        y = np.asarray(run_case(case, FP32).outputs["y"], dtype=np.float32)
        np.testing.assert_array_equal(y, x.reshape(shape).transpose(axes).reshape(-1, 128))
