"""softmax_groups_tm outputs a broken kernel could not produce, its pinned
cycle counts and the one-binary rule.

- Each group of G features sums to 1 (keep + G floor with unimix), the
  output is not the whole-row softmax, not a softmax over the wrong group
  size, and equals the models' own formulas: DreamerV3's
  ``(1 - u) * softmax(logits) + u / classes`` on [stoch, classes] = 32 x 32
  and TD-MPC2's SimNorm ``softmax(x.view(..., -1, 8), -1)``.
- Cycles: AGG path (G >= 17, n = 128 // G) s_n + 9 B + floor(T / cap) +
  T (4 n + 2) + 1, cap = 128 // n, s_n = 3 + log2 n (n 1 / 2 / 4), 9 / 10 /
  11 / 12 (n 3 / 5 / 6 / 7), B = ceil(T / cap); XOR path (G = 8 / 16, L =
  log2 G levels) 8 + (4 L + 7) B + floor(T / 64) + T (6 L + 4); SEG path
  (other G <= 15, L = ceil(log2 G)) s_L + (6 L + 7) B + floor(T / 64) +
  T (8 L + 4), s_L = 11 / 12 / 13 / 14 (L 4 / 1 / 2 / 3); B = ceil(T / 64)
  on both; T = rows * ceil(features / (n G)) tiles.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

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
    n = 128 // group
    tiles = rows * -(-features // (n * group))
    if group >= 17:
        cap = 128 // n
        start = {1: 3, 2: 4, 4: 5, 3: 9, 5: 10, 6: 11, 7: 12}[n]
        return start + 9 * -(-tiles // cap) + tiles // cap + tiles * (4 * n + 2) + 1
    batches = -(-tiles // 64)
    if group in (8, 16):
        levels = int(math.log2(group))
        return 8 + (4 * levels + 7) * batches + tiles // 64 + tiles * (6 * levels + 4)
    levels = math.ceil(math.log2(group))
    start = {4: 11, 1: 12, 2: 13, 3: 14}[levels]
    return start + (6 * levels + 7) * batches + tiles // 64 + tiles * (8 * levels + 4)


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


@pytest.mark.parametrize(
    "name", ["rvt2_upsample", "dreamer48", "odd_groups[group=5]", "odd_groups[group=40]"]
)
def test_groups_not_dividing_128(kernel, cases, run_case, name):
    """Tile-packed groups (n = 128 // G a tile): each group sums to 1, the
    model formula holds, and it is not a softmax over the wrong grouping."""
    y, x, p = _run(kernel, cases, run_case, name)
    g, rows, f = p["group"], p["rows"], p["features"]
    ref = _ref()
    yu, xu = ref.unpack(y, g, f), ref.unpack(x, g, f)
    keep, floor = p["mix_keep"], p["mix_floor"]
    probs = torch.softmax(torch.from_numpy(xu).view(rows, -1, g), -1).view(rows, -1).numpy()
    np.testing.assert_allclose(yu, probs / keep + floor, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(yu.reshape(rows, -1, g).sum(-1), 1 / keep + g * floor, rtol=1e-5)
    assert yu.max() > 0.5, "not peaked"
    other = g + 1 if f % (g + 1) == 0 else g * 2
    if f % other == 0:
        wrong = torch.softmax(torch.from_numpy(xu).view(rows, -1, other), -1).view(rows, -1)
        assert not np.allclose(yu, wrong.numpy(), atol=1e-3), f"softmax over groups of {other}"
    contiguous = (
        torch.softmax(torch.from_numpy(x[:, :f]).view(rows, -1, g), -1).view(rows, -1).numpy()
    )
    assert not np.allclose(yu, contiguous, atol=1e-3), "groups straddling the tiles"


def _ref():
    spec = importlib.util.spec_from_file_location(
        "softmax_groups_tm_ref", Path(__file__).with_name("reference.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
        "RVT-2 upsample 9, 4096 px packed 14 a tile": expected_cycles(1, 9 * 4096, 9),
        "DreamerV3 z 32x48, 16 envs": expected_cycles(16, 1536, 48),
    }
    for name, cyc in table.items():
        print(f"{name}: {cyc}")
    assert table["TD-MPC2 SimNorm 563 x 512 / 8"] < 23 * 563 * 4
