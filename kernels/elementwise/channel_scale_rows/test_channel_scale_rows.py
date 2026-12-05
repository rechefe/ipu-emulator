"""channel_scale_rows: the pinned cycle count, one binary, and an output a
broken kernel could not produce."""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def expected_cycles(rows, features, **_):
    """Setup 2 + HALT, G one word a tile, E one word a tile and one a row."""
    return 3 + -(-features // 128) * (rows + 2)


def test_cycles_are_three_plus_tiles_times_rows_plus_two(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        assert result.cycles == expected_cycles(**case.values), case.name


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
