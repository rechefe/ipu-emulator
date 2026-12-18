"""GroupNorm + Mish outputs that a broken kernel could not produce (time-major).

The golden comparison alone would pass a kernel matching a reference that is
trivial on the data. These tests run the kernel on inputs of their own and
check properties of GroupNorm itself, with x as ``[T, channels]``:

* the output is not constant, not x, and FiLM changes it;
* per-group affine invariance: x[:, g] -> a_g * x[:, g] + b_g (a_g > 0)
  leaves y unchanged, which fails a kernel that normalizes per channel, per
  step, over all channels, or with the wrong group boundaries;
* locality: changing one group's x changes that group's outputs only, also
  where groups straddle a 128-channel tile (cpg 25);
* undoing FiLM gives values in Mish's range (>= -0.3089).
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.cases import inputs_for
from ipu_harness.params import plan_case
from ipu_harness.runner import RunOptions
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
MISH_MIN = -0.30884


def _case(kernel, cases, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    return case, plan.params, inputs_for(case, plan).tensors


def _run_with_x(run_case, case, x, tmp_path, name):
    path = tmp_path / f"{name}.npy"
    np.save(path, np.ascontiguousarray(x, dtype=np.float32))
    result = run_case(case, FP32, RunOptions(inputs={"x": path}))
    assert result.passed, result.describe()
    return np.asarray(result.outputs["y"])


def _groups(params):
    cpg = params["channels"] // params["groups"]
    return [slice(g * cpg, (g + 1) * cpg) for g in range(params["groups"])]


def check_not_degenerate(y, x, scale, bias):
    """Raise AssertionError unless ``y`` could be FiLM(Mish(GroupNorm(x)))."""
    if not y.std() > 0.1:
        raise AssertionError("output is (near) constant")
    if np.allclose(y, x, atol=1e-2):
        raise AssertionError("output equals the input")
    usable = np.broadcast_to(np.abs(scale) > 0.1, y.shape)
    m = ((y - bias[None, :]) / scale[None, :])[usable]
    if m.min() < MISH_MIN - 1e-3:
        raise AssertionError("un-FiLMed output below Mish's minimum")
    if not (m > 1.0).any():
        raise AssertionError("un-FiLMed output never leaves Mish's flat part")


def test_the_default_case_is_not_degenerate(kernel, cases, run_case):
    case, params, ins = _case(kernel, cases, "default")
    assert params["film"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    check_not_degenerate(np.asarray(result.outputs["y"]), ins["x"], ins["scale"], ins["bias"])


def test_the_guard_fails_on_degenerate_outputs(kernel, cases):
    _, _, ins = _case(kernel, cases, "default")
    x, scale, bias = ins["x"], ins["scale"], ins["bias"]
    for fake in (np.full_like(x, 0.5), x, scale[None, :] * -0.5 + bias[None, :] + 0 * x):
        with pytest.raises(AssertionError):
            check_not_degenerate(fake, x, scale, bias)


def test_film_changes_the_output(kernel, cases, run_case):
    (with_film,) = [c for c in cases if c.name == "dp3[channels=1024,film=true]"]
    (without,) = [c for c in cases if c.name == "dp3[channels=1024,film=false]"]
    y1 = np.asarray(run_case(with_film, FP32).outputs["y"])
    y0 = np.asarray(run_case(without, FP32).outputs["y"])
    assert not np.allclose(y0, y1, atol=1e-2), "film = true gives the film = false output"


@pytest.mark.parametrize("name", ["default", "odd_groups[channels=200,film=true]"])
def test_per_group_affine_invariance(kernel, cases, run_case, tmp_path, name):
    case, params, ins = _case(kernel, cases, name)
    x = ins["x"].astype(np.float64)
    y = _run_with_x(run_case, case, x, tmp_path, "x")
    rng = np.random.default_rng(3)
    moved = x.copy()
    for cols in _groups(params):
        moved[:, cols] = rng.uniform(0.5, 4.0) * x[:, cols] + rng.uniform(-3.0, 3.0)
    y_moved = _run_with_x(run_case, case, moved, tmp_path, "moved")
    np.testing.assert_allclose(y_moved, y, rtol=1e-3, atol=2e-4)


@pytest.mark.parametrize("name", ["default", "odd_groups[channels=200,film=true]"])
def test_a_group_only_changes_its_own_outputs(kernel, cases, run_case, tmp_path, name):
    case, params, ins = _case(kernel, cases, name)
    groups = _groups(params)
    x = ins["x"].astype(np.float64)
    y = _run_with_x(run_case, case, x, tmp_path, "x")
    changed = x.copy()
    changed[:, groups[2]] = np.random.default_rng(5).standard_normal(changed[:, groups[2]].shape)
    y_changed = _run_with_x(run_case, case, changed, tmp_path, "changed")
    for g, cols in enumerate(groups):
        same = np.allclose(y_changed[:, cols], y[:, cols], rtol=1e-6, atol=1e-6)
        assert same == (g != 2), f"group {g}: output {'changed' if not same else 'unchanged'}"
