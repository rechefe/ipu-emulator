"""softmax_groups_tm outputs a broken kernel could not produce, its pinned
cycle counts and the one-binary rule.

- Each group of G features sums to 1 (keep + G floor with unimix), the
  output is not the whole-row softmax, not a softmax over the wrong group
  size, and equals the models' own formulas: DreamerV3's
  ``(1 - u) * softmax(logits) + u / classes`` on [stoch, classes] = 32 x 32
  and TD-MPC2's SimNorm ``softmax(x.view(..., -1, 8), -1)``.
- Cycles: AGG path (G >= 32, n = 128 / G) s_n + 9 B + floor(T / G) + T (4 n
  + 2) + 1, s_n = 3 + log2 n, B = ceil(T / G); XOR path (G = 8 / 16, L =
  log2 G levels) 8 + (4 L + 7) B + floor(T / 64) + T (6 L + 4), B = ceil(T /
  64); T = rows * ceil(features / 128) tiles.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LOG2E = float(np.float32(math.log2(math.e)))


def expected_cycles(rows: int, features: int, group: int) -> int:
    tiles = rows * -(-features // 128)
    if group >= 32:
        n = 128 // group
        return (
            3
            + int(math.log2(n))
            + 9 * -(-tiles // group)
            + tiles // group
            + tiles * (4 * n + 2)
            + 1
        )
    levels = int(math.log2(group))
    return 8 + (4 * levels + 7) * -(-tiles // 64) + tiles // 64 + tiles * (6 * levels + 4)


def _run(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    x = np.asarray(inputs_for(case, plan).tensors["x"], np.float64)
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    return np.asarray(result.outputs["y"], np.float64), x, plan.params


def test_dreamer_categorical_with_unimix(kernel, cases, run_case):
    y, x, p = _run(kernel, cases, run_case, "default")
    logits = torch.from_numpy(x).reshape(p["rows"], 32, 32)
    probs = torch.softmax(logits, -1)
    want = (0.99 * probs + 0.01 / 32).reshape(p["rows"], -1).numpy()
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-6)
    sums = y.reshape(p["rows"], 32, 32).sum(-1)
    np.testing.assert_allclose(sums, 1.0, rtol=1e-5)
    assert y.max() > 0.5, "not peaked: the logits' spread was lost"
    whole = torch.softmax(torch.from_numpy(x), -1).numpy()
    assert not np.allclose(y, whole, atol=1e-3), "a whole-row softmax"


@pytest.mark.parametrize("name", ["simnorm[rows=5]", "groups[rows=3,features=384,group=16]"])
def test_simnorm_groups(kernel, cases, run_case, name):
    y, x, p = _run(kernel, cases, run_case, name)
    g = p["group"]
    want = torch.softmax(torch.from_numpy(x).view(p["rows"], -1, g), -1).view(p["rows"], -1).numpy()
    np.testing.assert_allclose(y, want, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(y.reshape(p["rows"], -1, g).sum(-1), 1.0, rtol=1e-5)
    for other in {8, 16, 32} - {g}:
        wrong = torch.softmax(torch.from_numpy(x).view(p["rows"], -1, other), -1).view(
            p["rows"], -1
        )
        assert not np.allclose(y, wrong.numpy(), atol=1e-3), f"softmax over groups of {other}"
    assert y.std() > 0.05


def test_cycles_follow_the_formula(kernel, cases, run_case):
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        v = case.values
        want = expected_cycles(v["rows"], v["features"], v["group"])
        assert result.cycles == want, (case.name, result.cycles, want)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"


def test_model_shape_table():
    """Cycles at the model shapes (the formulas above)."""
    table = {
        "DreamerV3 z 32x32, 16 envs": expected_cycles(16, 1024, 32),
        "TD-MPC2 SimNorm 563 x 512 / 8": expected_cycles(563, 512, 8),
        "SimNorm-16 64 x 512": expected_cycles(64, 512, 16),
        "G 128, 64 x 512": expected_cycles(64, 512, 128),
    }
    for name, cyc in table.items():
        print(f"{name}: {cyc}")
    assert table["TD-MPC2 SimNorm 563 x 512 / 8"] < 23 * 563 * 4
