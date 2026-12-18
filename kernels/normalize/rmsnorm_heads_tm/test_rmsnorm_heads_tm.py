"""rmsnorm_heads_tm: per-head normalization a broken kernel could not
produce (each head unit-RMS after undoing w, and not the whole-row norm),
the cycle count, one binary, and the even-heads limit."""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan, inputs_for(case, plan).tensors


def test_every_head_is_normalized_on_its_own(kernel, cases, run_case):
    case, plan, ins = _case(kernel, cases, "default")
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    t, h, eps = case.values["tokens"], case.values["heads"], plan.params["eps"]
    x = np.asarray(ins["x"], dtype=np.float64).reshape(t, h, 64)
    w = np.asarray(ins["w"], dtype=np.float64)
    y = np.asarray(result.outputs["y"], dtype=np.float64).reshape(t, h, 64)
    assert y.std() > 0.1
    ms = (x * x).mean(axis=-1)
    np.testing.assert_allclose(
        np.sqrt(((y / w) ** 2).mean(axis=-1)), np.sqrt(ms / (ms + eps)), rtol=1e-4
    )
    rows = x.reshape(t, h // 2, 128)
    whole_row = rows / np.sqrt((rows * rows).mean(axis=-1, keepdims=True) + eps)
    assert not np.allclose(y / w, whole_row.reshape(t, h, 64), atol=1e-2), "normalized per row"
    swapped = x / np.sqrt(np.roll(ms, 1, axis=1)[..., None] + eps) * w
    assert not np.allclose(y, swapped, atol=1e-2), "a neighbour head's scale"


def test_cycles_are_five_a_row_plus_four_a_group_plus_eight(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        rows = case.values["tokens"] * case.values["heads"] // 2
        assert result.cycles == 5 * rows + 4 * -(-rows // 64) + 8, case.name


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


@pytest.mark.parametrize("heads", [1, 3, 15])
def test_an_odd_head_count_is_refused(kernel, heads):
    with pytest.raises(PlanError, match="heads"):
        plan_case(kernel, {"tokens": 4, "heads": heads}, FP32)


def test_an_even_head_count_is_accepted(kernel):
    plan_case(kernel, {"tokens": 4, "heads": 2}, FP32)
