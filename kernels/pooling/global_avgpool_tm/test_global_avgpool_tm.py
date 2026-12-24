"""global_avgpool_tm: the pinned cycle count, one binary, and an output a
broken kernel could not produce."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_harness.tables import declared
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_are_four_plus_a_word_a_row(kernel, cases, run_case):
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


def test_the_output_is_the_pixel_mean(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    x = np.asarray(inputs_for(case, plan).tensors["x"], dtype=np.float64)
    result = run_case(case, FP32)
    y = np.asarray(result.outputs["y"], dtype=np.float64)[0]
    np.testing.assert_allclose(y, x.mean(0), rtol=1e-5, atol=1e-6)
    for wrong in (x.sum(0), x[0], x[-1], x.max(0)):
        assert not np.allclose(y, wrong, atol=1e-3)


def test_one_tile_is_walked_once(kernel):
    """No prefetch back to row 1, which would stream x a second time."""
    x = declared(plan_case(kernel, {"pixels": 22500, "channels": 40}, FP32))["x"]
    assert (x.repetitions, x.jump_back) == (1, 0)
