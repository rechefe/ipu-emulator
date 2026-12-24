"""swiglu_gate outputs a broken kernel could not produce, its cycle count on
every case, and the one binary a gate.

The golden comparison alone would pass a reference that is trivial on the
data; these checks fail an output that is constant, a pass-through of g or u,
silu(g) without the u factor, g * u without the silu, and a schedule that
drifts from 3 words per row.
"""

from __future__ import annotations

import numpy as np

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _run(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    tensors = inputs_for(case, plan).tensors
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    return result, plan, np.asarray(tensors["g"]), np.asarray(tensors["u"])


def test_not_degenerate(kernel, cases, run_case):
    result, _, g, u = _run(kernel, cases, run_case, "default")
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    assert y.shape == g.shape
    assert y.std() > 0.05, "output is (near) constant"
    np.testing.assert_allclose(y, _silu(g) * u, rtol=1e-5, atol=1e-6)
    for name, wrong in {
        "g": g,
        "u": u,
        "silu(g)": _silu(g),
        "g * u": g * u,
        "sigmoid(g) * u": u / (1.0 + np.exp(-g)),
    }.items():
        assert not np.allclose(y, wrong, rtol=1e-2, atol=1e-3), f"output equals {name}"


def test_three_cycles_per_row_and_two_for_a_product(kernel, cases, run_case):
    formula = cycle_formula(kernel)
    """The loop runs at its LOAD floor: 3 words a row (2 with no gate), plus
    setup and HALT, on every case."""
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        v = case.values
        assert result.cycles == formula(v), (case.name, result.cycles)


def test_a_gate_is_one_program(kernel, cases):
    cache = AssemblyCache()
    gates = {case.values.get("gate", 11) for case in cases}
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == len(gates), (
        f"{cache.assembled} distinct programs over {len(cases)} cases"
    )
