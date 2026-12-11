"""spatial_softmax_tm: its pinned cycles, the one-binary rule, and keypoints a
broken kernel could not produce.

- Cycles: ``6 + tiles * (6 N + 5)``, N = H * W (one MULT a word: max 1,
  exp 2, three reductions 1 each, a pixel); Diffusion Policy's 3 x 3 map:
  65 (32 keypoints), 242 (512 channels).
- Every keypoint lies in the grid's box, and the large-logit case is not the
  uniform average (the max is subtracted, nothing overflows to inf / nan).
"""

from __future__ import annotations

import numpy as np
import pytest

from ipu_harness.assembly import AssemblyCache, assemble
from ipu_harness.params import PlanError, plan_case
from ipu_isa.formats import ElementFormat

FP32 = ElementFormat.FP32


def expected_cycles(channels: int, h: int, w: int) -> int:
    return 6 + -(-channels // 128) * (6 * h * w + 5)


def test_every_case_renders_one_program(kernel, cases):
    cache = AssemblyCache()
    for case in cases:
        assemble(plan_case(kernel, case.values, FP32, case=case.decl), cache)
    assert cache.assembled == 1


def test_cycles(cases, run_case):
    for case in cases:
        v = case.values
        result = run_case(case, FP32)
        assert result.passed, (case.name, result.describe())
        assert result.cycles == expected_cycles(v["channels"], v["H"], v["W"]), (
            case.name,
            result.cycles,
        )
        y = np.asarray(result.outputs["y"], dtype=np.float64)
        assert np.all(np.abs(y) <= 1.0 + 1e-5), case.name
    assert expected_cycles(32, 3, 3) == 65
    assert expected_cycles(512, 3, 3) == 242


def test_large_logits_pick_the_peak(cases, run_case):
    (case,) = [c for c in cases if c.name == "large_logits"]
    result = run_case(case, FP32)
    assert result.passed, result.describe()
    y = np.asarray(result.outputs["y"], dtype=np.float64)
    # spread 100: each channel's softmax is ~one-hot, so E[x] is a grid
    # coordinate (-1, -1/3, 1/3, 1 on a 4 x 4 map), not the mean 0.
    grid = np.array([-1.0, -1 / 3, 1 / 3, 1.0])
    assert np.all(np.isfinite(y))
    assert np.median(np.min(np.abs(y[..., None] - grid), axis=-1)) < 1e-3


@pytest.mark.parametrize(("h", "w"), [(1, 1), (9, 15), (12, 12), (128, 128)])
def test_maps_outside_2_to_128_pixels_are_refused(kernel, h, w):
    """N = H * W must be 2 .. 128 (px / py one a lane of R0 / R1)."""
    with pytest.raises(PlanError) as error:
        plan_case(kernel, {"channels": 4, "H": h, "W": w}, FP32)
    assert error.value.key == "derived.n_ok"


@pytest.mark.parametrize(("h", "w"), [(1, 2), (8, 16)])
def test_maps_of_2_and_128_pixels_plan(kernel, h, w):
    plan_case(kernel, {"channels": 4, "H": h, "W": w}, FP32)
