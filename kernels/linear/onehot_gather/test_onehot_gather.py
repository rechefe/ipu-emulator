"""onehot_gather: its cycle model, the one-hot itself (one 1.0 a valid row,
the rest exactly 0.0), the cost next to gemm_tm's selection, and the
one-binary rule."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


def expected_cycles(p):
    """The header's count: 5 + cv (3 tokens + 2)."""
    return 5 + -(-p["classes"] // LANES) * (3 * p["tokens"] + 2)


def gemm_tm_cycles(tokens, in_features, out_features):
    """gemm_tm's header formula, VE tiles only (out % 128 == 0), no bias."""
    ct_in, ct_out = -(-in_features // LANES), out_features // LANES
    return 9 + tokens * (2 + ct_out * (in_features + ct_in) + 1)


@pytest.mark.parametrize("name", ["default", "bins", "full", "out_of_range"])
def test_cycles_follow_the_header_formula(kernel, cases, run_case, name):
    for case in [c for c in cases if c.name.split("[")[0] == name]:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = plan_case(kernel, case.values, FP32, case=case.decl).params
        assert result.cycles == expected_cycles(p), (case.name, result.cycles)
        x = np.asarray(result.outputs["x"]).reshape(p["tokens"], -1)[:, : p["classes"]]
        assert set(np.unique(x)) <= {0.0, 1.0}
        if name != "out_of_range":
            assert np.all(x.sum(axis=1) == 1.0)


def test_the_model_costs():
    """DreamerV3 32 x 32 and RT-1 11 x 256: the one-hot is small next to the
    selecting GEMM (e.g. D 512 out of the table)."""
    dreamer = expected_cycles(dict(tokens=32, classes=32))
    rt1 = expected_cycles(dict(tokens=11, classes=256))
    assert (dreamer, rt1) == (103, 75)
    assert dreamer < 0.05 * gemm_tm_cycles(32, 32, 512)
    assert rt1 < 0.05 * gemm_tm_cycles(11, 256, 512)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
