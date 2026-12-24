"""channel_scale_rows: the pinned cycle count, one binary, and an output a
broken kernel could not produce."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_harness.tables import declared
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def test_cycles_follow_the_formula(kernel, cases, run_case):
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


def test_the_output_is_the_sigmoid_scaled_map(kernel, cases, run_case):
    (case,) = [c for c in cases if c.name == "default"]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    ins = inputs_for(case, plan).tensors
    x = np.asarray(ins["x"], dtype=np.float64)
    s = np.asarray(ins["s"], dtype=np.float64).reshape(1, -1)
    result = run_case(case, FP32)
    out = np.asarray(result.outputs["out"], dtype=np.float64)
    np.testing.assert_allclose(out, x / (1.0 + np.exp(-s)), rtol=1e-5, atol=1e-6)
    for wrong in (x, x * s, x * np.tanh(s)):
        assert not np.allclose(out, wrong, atol=1e-2)


@pytest.mark.parametrize(("rows", "features"), [(22500, 40), (5625, 144), (1444, 288)])
def test_a_large_map_is_walked_once(kernel, rows, features):
    """EfficientNet-B3's SE maps: blocks of 2048 rows, not a pass a tile; one tile in order."""
    found = declared(plan_case(kernel, {"rows": rows, "features": features}, FP32))
    for name in ("x", "out"):
        table = found[name]
        once = [b for b, n in ((table.jump_back, table.repetitions), *table.wider) if n == 1]
        assert min(once) < 2048, name  # three banks
