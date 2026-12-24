"""maxpool_points outputs a broken kernel could not produce, its cycle model,
and the one-binary rule.

The golden comparison already fails a kernel that lets a padding lane into a
frame's max (the generated padding is random, the negative case's below every
real value); these checks also fail an output that is constant, the max over
the wrong frame or over the whole row, and pin the measured cycles to the
header's formula (the slot floor, one word per (channel, tile) row, for
ftiles >= 3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.cases import inputs_for
from ipu_harness.cycles import cycle_formula
from ipu_harness.manifest import load_manifest
from ipu_harness.params import plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32
LANES = 128


_CYCLES = cycle_formula(load_manifest(Path(__file__).parent))


def cycle_model(channels, frames, points):
    """cycles.py's count, for the tests here and the chains that add it up."""
    return _CYCLES({"channels": channels, "frames": frames, "points": points})


def check_not_degenerate(y, x, frames, points):
    """Raise AssertionError unless ``y`` [frames, channels] is the per-frame max of x."""
    channels = x.shape[0]
    frame = x.reshape(channels, frames, -1)
    if frames > 1 and np.allclose(y[0], y[1]):
        raise AssertionError("the frames give the same output")
    if np.allclose(y, frame.max(axis=2).T):
        raise AssertionError("the padding lanes are in the max")
    np.testing.assert_array_equal(y, frame[:, :, :points].max(axis=2).T)


@pytest.mark.parametrize("name", ["default", "points[points=300]", "negative"])
def test_the_output_is_each_frames_max(kernel, cases, run_case, name):
    (case,) = [c for c in cases if c.name == name]
    plan = plan_case(kernel, case.values, FP32, case=case.decl)
    x = inputs_for(case, plan).tensors["x"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    p = case.values
    if p["points"] % LANES:
        check_not_degenerate(np.asarray(result.outputs["y"]), x, p["frames"], p["points"])
    assert result.cycles == cycle_model(p["channels"], p["frames"], p["points"])


def test_every_case_runs_in_the_modelled_cycles(kernel, cases, run_case):
    """All cases, not three: the max(3, ftiles) branch (points <= 256), channels
    1 / 128 / 129 and frames 1 / 3 each meet the emulator's count."""
    for case in cases:
        result = run_case(case, FP32)
        assert result.passed, result.describe()
        p = case.values
        assert result.cycles == cycle_model(p["channels"], p["frames"], p["points"]), case.name


def test_the_guard_fails_on_the_padding_and_the_wrong_frame():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, (5, 2 * 384)).astype(np.float32)
    right = x.reshape(5, 2, -1)[:, :, :300].max(axis=2).T
    check_not_degenerate(right, x, 2, 300)
    with pytest.raises(AssertionError):
        check_not_degenerate(x.reshape(5, 2, -1).max(axis=2).T, x, 2, 300)
    with pytest.raises(AssertionError):
        check_not_degenerate(right[::-1], x, 2, 300)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1, f"{cache.assembled} distinct programs over {len(cases)} cases"
